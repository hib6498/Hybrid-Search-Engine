import asyncio
import logging
import time
from models.search_models import SearchRequest, SearchResponse, SearchResult
from app_state import state
from lib.search_index import build_semantic_results, search_keyword, search_semantic
from lib.rrf_fusion import rrf_fusion
from lib.stage_timer import RequestTimingMiddleware
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Server starting — loading indexes")
    await state.load()
    yield
    await state.aclose()


def run_in_thread(stage: str, fn, *args):
    """Run `fn` on a worker thread and record how long it waited for a thread
    ("<stage>.queue_wait") and how long it ran once started ("<stage>.run").

    The wall-clock time around the await also includes the event loop resuming
    the coroutine. Comparing the three tells a saturated thread pool, slow
    execution inside the thread, and event-loop delay apart.
    """
    submitted = time.perf_counter()

    def runner():
        started = time.perf_counter()
        state.timer.record(f"{stage}.queue_wait", (started - submitted) * 1000)
        try:
            return fn(*args)
        finally:
            state.timer.record(f"{stage}.run", (time.perf_counter() - started) * 1000)

    return asyncio.to_thread(runner)


app = FastAPI(lifespan=lifespan)
app.add_middleware(RequestTimingMiddleware, timer=state.timer)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    handler_started = time.perf_counter()
    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(
            status_code=400, detail="mode must be hybrid | semantic | keyword"
        )

    async def compute(vec) -> list[dict]:
        # SBERT / FAISS / BM25 are synchronous and CPU-bound. Run them in worker
        # threads so the event loop stays free for other requests (cache hits,
        # lock polling, /health). `vec` is the embedding the cache layer already
        # computed for this request. If there isn't one (cache off / Redis down),
        # get it from the batched encoder here, so encoding never runs inside the
        # search worker threads.
        if vec is None and req.mode in ("semantic", "hybrid"):
            with state.timer.measure("search.encode_fallback"):
                vec = await state.encoder.encode(req.query)

        async def semantic():
            with state.timer.measure("search.faiss"):
                if state.searcher is not None:
                    # Optional path: concurrent searches share one FAISS call.
                    scores, indices = await state.searcher.search(vec, req.top_k)
                    return build_semantic_results(state.df, scores, indices)
                return await run_in_thread(
                    "search.faiss",
                    search_semantic,
                    state.model,
                    state.faiss_index,
                    state.df,
                    req.query,
                    req.top_k,
                    vec,
                )

        async def keyword():
            with state.timer.measure("search.bm25"):
                return await run_in_thread(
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

    response = SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**r) for r in results],
        cached=cache_type is not None,
        cache_type=cache_type,
    )
    state.timer.record("request.handler", (time.perf_counter() - handler_started) * 1000)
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

    faiss_info = {"status": "unbatched"}
    if state.searcher:
        faiss_info = {"status": "ok", **state.searcher.stats()}

    return {
        "status": "ok",
        "questions": state.df.shape[0],
        "vectors": state.faiss_index.ntotal,
        "cache": cache_info,
        "encoder": encoder_info,
        "faiss_search": faiss_info,
        "stages": state.timer.snapshot(),
    }


@app.delete("/cache")
async def clear_cache():
    if state.cache is None:
        raise HTTPException(status_code=503, detail="Cache unavailable")
    try:
        cleared = await state.cache.clear()
        return {"cleared": cleared}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# if __name__ == "__main__":
#     uvicorn.run(app, host="localhost", port="8000")
