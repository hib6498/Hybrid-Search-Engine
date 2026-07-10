import os
import json
import logging
import numpy as np
import pandas as pd
import faiss
import bm25s
import redis
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

DATA_PATH   = "./data/so_cleaned.csv"
EMB_PATH    = "./output/so_embeddings.npy"
BM25_PATH   = "./output/so_bm25_index"
FAISS_PATH  = "./output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"
CACHE_TTL   = 3600

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Server starting — loading indexes")

    if not all([os.path.exists(p) for p in [DATA_PATH, EMB_PATH, BM25_PATH, FAISS_PATH]]):
        raise RuntimeError("One or more indexes missing — run build_indexes.py first")

    log.info("Loading dataset")
    state["df"] = pd.read_csv(DATA_PATH).reset_index(drop=True)
    log.info(f"Dataset loaded — {state['df'].shape[0]} questions")

    log.info("Loading BM25 index")
    state["bm25"] = bm25s.BM25.load(BM25_PATH, mmap=True)
    log.info("BM25 index loaded")

    log.info("Loading FAISS index")
    state["faiss"] = faiss.read_index(FAISS_PATH)
    log.info(f"FAISS index loaded — {state['faiss'].ntotal} vectors")

    log.info(f"Loading SBERT model — {SBERT_MODEL}")
    state["model"] = SentenceTransformer(SBERT_MODEL)
    log.info("SBERT model loaded")

    log.info("Connecting to Redis")
    state["cache"] = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
    try:
        state["cache"].ping()
        log.info("Redis connected")
    except redis.ConnectionError:
        log.warning("Redis unavailable — running without cache")
        state["cache"] = None

    log.info("All indexes ready — accepting requests")
    yield

    log.info("Server shutting down — clearing state")
    state.clear()

app = FastAPI(lifespan=lifespan)

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    mode:  str = "hybrid"

class SearchResult(BaseModel):
    title:     str
    tags:      str
    score:     float
    method:    str

class SearchResponse(BaseModel):
    query:   str
    mode:    str
    results: list[SearchResult]
    cached:  bool = False

def cache_key(query: str, top_k: int, mode: str) -> str:
    return f"search:{mode}:{top_k}:{query.strip().lower()}"

def get_cached(key: str):
    cache = state.get("cache")
    if cache is None:
        return None
    try:
        value = cache.get(key)
        if value:
            log.info(f"Cache hit — {key}")
            return json.loads(value)
    except redis.RedisError as e:
        log.warning(f"Redis read error — {e}")
    return None

def set_cached(key: str, value: list):
    cache = state.get("cache")
    if cache is None:
        return
    try:
        cache.setex(key, CACHE_TTL, json.dumps(value))
        log.info(f"Cache set — {key} (TTL {CACHE_TTL}s)")
    except redis.RedisError as e:
        log.warning(f"Redis write error — {e}")

def search_semantic(query: str, top_k: int):
    vec = state["model"].encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32").reshape(1, -1)

    scores, indices = state["faiss"].search(vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            continue
        row = state["df"].iloc[idx]
        results.append({
            "id":    int(idx),
            "title": row["Title"],
            "tags":  str(row["Tags"]),
            "score": float(score),
            "rank":  rank,
            "method": "semantic"
        })
    return results

def search_keyword(query: str, top_k: int):
    tokens = bm25s.tokenize(query, stopwords="en")
    indices, scores = state["bm25"].retrieve(tokens, k=top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        row = state["df"].iloc[int(idx)]
        results.append({
            "id":    int(idx),
            "title": row["Title"],
            "tags":  str(row["Tags"]),
            "score": float(score),
            "rank":  rank,
            "method": "keyword"
        })
    return results

def rrf_fusion(lists: list[list[dict]], top_k: int, k: int = 60):
    rrf_scores = {}
    doc_store  = {}

    for ranked_list in lists:
        for item in ranked_list:
            doc_id = item["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + item["rank"] + 1)
            if doc_id not in doc_store:
                doc_store[doc_id] = item

    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    results = []
    for doc_id in sorted_ids[:top_k]:
        doc = doc_store[doc_id].copy()
        doc["score"]  = round(rrf_scores[doc_id], 6)
        doc["method"] = "hybrid"
        results.append(doc)
    return results

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if req.mode not in ("hybrid", "semantic", "keyword"):
        raise HTTPException(status_code=400, detail="mode must be hybrid | semantic | keyword")

    log.info(f"Query: '{req.query}' | mode: {req.mode} | top_k: {req.top_k}")

    key    = cache_key(req.query, req.top_k, req.mode)
    cached = get_cached(key)

    if cached:
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            results=[SearchResult(**r) for r in cached],
            cached=True
        )

    if req.mode == "semantic":
        results = search_semantic(req.query, req.top_k)

    elif req.mode == "keyword":
        results = search_keyword(req.query, req.top_k)

    else:
        results = rrf_fusion(
            [search_semantic(req.query, req.top_k),
             search_keyword(req.query, req.top_k)],
            req.top_k
        )

    serializable = [
        {k: v for k, v in r.items() if k in SearchResult.model_fields}
        for r in results
    ]
    set_cached(key, serializable)

    log.info(f"Returning {len(results)} results")

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**r) for r in serializable],
        cached=False
    )

@app.get("/health")
def health():
    cache_status = "unavailable"
    if state.get("cache"):
        try:
            state["cache"].ping()
            cache_status = "ok"
        except:
            cache_status = "down"

    return {
        "status":    "ok",
        "questions": len(state["df"]),
        "vectors":   state["faiss"].ntotal,
        "cache":     cache_status
    }

@app.delete("/cache")
def clear_cache():
    cache = state.get("cache")
    if cache is None:
        raise HTTPException(status_code=503, detail="Cache unavailable")
    try:
        keys = cache.keys("search:*")
        if keys:
            cache.delete(*keys)
        log.info(f"Cleared {len(keys)} cached queries")
        return {"cleared": len(keys)}
    except redis.RedisError as e:
        raise HTTPException(status_code=500, detail=str(e))