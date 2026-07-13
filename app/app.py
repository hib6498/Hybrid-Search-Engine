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
    state.clear()


app = FastAPI(lifespan=lifespan)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(
            status_code=400, detail="mode must be hybrid | semantic | keyword"
        )

    cached_results, cache_type = None, None
    if state.cache:
        cached_results, cache_type = await state.cache.get(
            req.query, req.top_k, req.mode
        )

    if cached_results:
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            results=[SearchResult(**r) for r in cached_results],
            cached=True,
            cache_type=cache_type,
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
    if state.cache:
        await state.cache.set(req.query, req.top_k, req.mode, serializable)

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**r) for r in serializable],
        cached=False,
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
