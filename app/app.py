import asyncio
import logging
from models.search_models import SearchRequest, SearchResponse, SearchResult
from app_state import state
from lib.search_index import search_keyword, search_semantic
from lib.rrf_fusion import rrf_fusion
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


app = FastAPI(lifespan=lifespan)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(
            status_code=400, detail="mode must be hybrid | semantic | keyword"
        )

    async def compute(vec) -> list[dict]:
        # SBERT / FAISS / BM25 are synchronous and CPU-bound. Run them in worker
        # threads so the event loop stays free for other requests (cache hits,
        # lock polling, /health). `vec` is the embedding the cache layer already
        # computed for this request (None => search_semantic embeds it itself).
        def semantic():
            return asyncio.to_thread(
                search_semantic,
                state.model,
                state.faiss_index,
                state.df,
                req.query,
                req.top_k,
                vec,
            )

        def keyword():
            return asyncio.to_thread(
                search_keyword, state.bm25, state.df, req.query, req.top_k
            )

        if req.mode == "semantic":
            results = await semantic()
        elif req.mode == "keyword":
            results = await keyword()
        else:
            # The two retrievers are independent — run them concurrently.
            sem_results, kw_results = await asyncio.gather(semantic(), keyword())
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

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**r) for r in results],
        cached=cache_type is not None,
        cache_type=cache_type,
    )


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

    return {
        "status": "ok",
        "questions": state.df.shape[0],
        "vectors": state.faiss_index.ntotal,
        "cache": cache_info,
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
