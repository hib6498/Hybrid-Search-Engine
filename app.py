import os
import logging
import numpy as np
import pandas as pd
import faiss
import bm25s
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

DATA_PATH   = "./output/so_cleaned.csv"
EMB_PATH    = "./output/so_embeddings.npy"
BM25_PATH   = "./output/so_bm25_index"
FAISS_PATH  = "./output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"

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

    if req.mode == "semantic":
        results = search_semantic(req.query, req.top_k)

    elif req.mode == "keyword":
        results = search_keyword(req.query, req.top_k)

    else:
        semantic_results = search_semantic(req.query, req.top_k)
        keyword_results  = search_keyword(req.query, req.top_k)
        results          = rrf_fusion([semantic_results, keyword_results], req.top_k)

    log.info(f"Returning {len(results)} results")

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(**{k: v for k, v in r.items() if k in SearchResult.model_fields}) for r in results]
    )

@app.get("/health")
def health():
    return {
        "status":    "ok",
        "questions": state["df"].shape[0],
        "vectors":   state["faiss"].ntotal
    }