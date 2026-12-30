import asyncio
import logging
import os
import time
from models.search_models import SearchRequest, SearchResponse, SearchResult
from app_state import state
from lib.search_index import search_keyword, search_semantic
from lib.rrf_fusion import rrf_fusion
from lib.stage_timer import (
    HANDLER_DONE,
    OUTCOME,
    REQUEST_STARTED,
    RequestTimingMiddleware,
)
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Server starting — loading indexes")
    await state.load()
    yield
    await state.aclose()


async def run_search(stage: str, fn, *args):
    """Run a synchronous search on a worker thread so the event loop stays free.

    "<stage>.queue_wait" is the time before the job started and "<stage>.run"
    the time it ran, which tells a saturated pool apart from slow execution.
    """
    submitted = time.perf_counter()

    def runner():
        started = time.perf_counter()
        state.timer.record(f"{stage}.queue_wait", (started - submitted) * 1000)
        try:
            return fn(*args)
        finally:
            state.timer.record(f"{stage}.run", (time.perf_counter() - started) * 1000)

    return await asyncio.get_running_loop().run_in_executor(state.search_pool, runner)


app = FastAPI(lifespan=lifespan)
app.add_middleware(RequestTimingMiddleware, timer=state.timer)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest, request: Request):
    started = request.scope.get(REQUEST_STARTED)
    if started is not None:
        # Body read, routing and request validation.
        state.timer.record(
            "http.before_handler", (time.perf_counter() - started) * 1000
        )

    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(
            status_code=400, detail="mode must be hybrid | semantic | keyword"
        )

    async def compute(vec) -> list[dict]:
        # FAISS and BM25 are synchronous and CPU-bound. Run them in worker threads
        # so the event loop stays free for other requests (cache hits, lock
        # polling, /health). `vec` is the embedding the cache layer already
        # computed for this request. If there isn't one (cache off / Redis down),
        # get it from the batched encoder here, so encoding never runs inside the
        # search worker threads.
        if vec is None and req.mode in ("semantic", "hybrid"):
            with state.timer.measure("search.encode_fallback"):
                vec = await state.encoder.encode(req.query)

        async def semantic():
            with state.timer.measure("search.faiss"):
                return await run_search(
                    "search.faiss",
                    search_semantic,
                    state.faiss_index,
                    state.df,
                    req.top_k,
                    vec,
                )

        async def keyword():
            with state.timer.measure("search.bm25"):
                return await run_search(
                    "search.bm25",
                    search_keyword,
                    state.bm25,
                    state.df,
                    req.query,
                    req.top_k,
                )

        if req.mode == "semantic":
            results = await semantic()
        elif req.mode == "keyword":
            results = await keyword()
        else:
            # The two retrievers are independent — run them concurrently.
            sem_results, kw_results = await asyncio.gather(semantic(), keyword())
            with state.timer.measure("search.rrf"):
                results = rrf_fusion([sem_results, kw_results], req.top_k)

        return [
            {k: v for k, v in r.items() if k in SearchResult.model_fields}
            for r in results
        ]

    if state.cache:
        # Cache hit, or single-flight: one request computes, the rest wait on it.
        results, cache_type = await state.cache.get_or_compute(
            req.query, req.top_k, req.mode, compute
        )
    else:
        results, cache_type = await compute(None), None

    with state.timer.measure("search.response"):
        response = SearchResponse(
            query=req.query,
            mode=req.mode,
            results=[SearchResult(**r) for r in results],
            cached=cache_type is not None,
            cache_type=cache_type,
        )
    request.scope[OUTCOME] = cache_type or "computed"
    request.scope[HANDLER_DONE] = time.perf_counter()
    return response


@app.get("/health")
async def health():
    cache_info = {"status": "unavailable"}
    if state.cache:
        try:
            await state.cache.redis.ping()
            stats = await state.cache.stats()
            cache_info = {"status": "ok", **stats}
        except Exception:
            cache_info = {"status": "down"}

    encoder_info = {"status": "unavailable"}
    if state.encoder:
        encoder_info = {
            "status": "ok",
            "device": str(state.model.device),
            **state.encoder.stats(),
        }

    return {
        "status": "ok",
        # Timings are per process, so this says which worker they came from.
        "pid": os.getpid(),
        "questions": state.df.shape[0],
        "vectors": state.faiss_index.ntotal,
        "index": type(state.faiss_index).__name__,
        "cache": cache_info,
        "encoder": encoder_info,
        "stages": state.timer.snapshot(),
    }


@app.delete("/stats")
async def reset_stats():
    """Zero the timings of the worker that serves this request."""
    state.timer.reset()
    if state.encoder:
        state.encoder.reset_stats()
    return {"pid": os.getpid()}


@app.delete("/cache")
async def clear_cache():
    if state.cache is None:
        raise HTTPException(status_code=503, detail="Cache unavailable")
    try:
        cleared = await state.cache.clear()
        return {"cleared": cleared}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

