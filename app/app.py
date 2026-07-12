import logging
import redis
from models.search_models import SearchRequest, SearchResponse, SearchResult
from lib.redis import cache_key, get_cached, set_cached
from app_state import state
from lib.search_index import search_keyword, search_semantic
from lib.rrf_fusion import rrf_fusion
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.WARN, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Server starting — loading indexes")
    await state.load()
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(
            status_code=400, detail="mode must be hybrid | semantic | keyword"
        )

    # log.info(f"Query: '{req.query}' | mode: {req.mode} | top_k: {req.top_k}")

    key = cache_key(req.query, req.top_k, req.mode)
    cached = await get_cached(state.cache, key)

    if cached:
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            results=[SearchResult(**r) for r in cached],
            cached=True,
        )

    if req.mode == "semantic":
        results = search_semantic(
            state.model, state.faiss_index, state.df, req.query, req.top_k
        )

    elif req.mode == "keyword":
        results = search_keyword(state.bm25, state.df, req.query, req.top_k)

    else:
        results = rrf_fusion(
            [
                search_semantic(
                    state.model, state.faiss_index, state.df, req.query, req.top_k
                ),
                search_keyword(state.bm25, state.df, req.query, req.top_k),
            ],
            req.top_k,
        )

    serializable = [
        {k: v for k, v in r.items() if k in SearchResult.model_fields} for r in results
    ]
    await set_cached(state.cache, key, serializable)

    # log.info(f"Returning {len(results)} results")

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**r) for r in serializable],
        cached=False,
    )


@app.get("/health")
async def health():
    cache_status = "unavailable"
    if state.cache:
        try:
            await state.cache.ping()
            cache_status = "ok"
        except:
            cache_status = "down"

    return {
        "status": "ok",
        "questions": state.df.shape[0],
        "vectors": state.faiss_index.ntotal,
        "cache": cache_status,
    }


@app.delete("/cache")
async def clear_cache():
    cache = state.cache
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache unavailable")
    try:
        keys = await cache.keys("search:*")
        if keys:
            await cache.delete(*keys)
        log.info(f"Cleared {len(keys)} cached queries")
        return {"cleared": len(keys)}
    except redis.RedisError as e:
        raise HTTPException(status_code=500, detail=str(e))

# if __name__ == "__main__":
#     uvicorn.run(app, host="localhost", port="8000")