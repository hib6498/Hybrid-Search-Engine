import threading

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from faiss import Index
import bm25s

# HuggingFace fast tokenizers can raise "Already borrowed" when one model is
# encoded from several threads at once. Search work now runs in worker threads
# (asyncio.to_thread), so every encode goes through this lock. Torch itself still
# uses multiple cores *inside* one encode call.
_ENCODE_LOCK = threading.Lock()


def embed_query(sbert: SentenceTransformer, query: str) -> np.ndarray:
    """Return a normalised float32 1-D embedding. Safe to call from any thread."""
    with _ENCODE_LOCK:
        return sbert.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")


def search_semantic(
    sbert: SentenceTransformer,
    faiss: Index,
    df: pd.DataFrame,
    query: str,
    top_k: int,
    vec: np.ndarray | None = None,
):
    # Reuse the embedding the cache layer already computed for this request.
    if vec is None:
        vec = embed_query(sbert, query)
    vec = vec.reshape(1, -1)

    scores, indices = faiss.search(vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx == -1:
            continue
        row = df.iloc[idx]
        results.append(
            {
                "id": int(idx),
                "title": row["Title"],
                "tags": str(row["Tags"]),
                "score": float(score),
                "rank": rank,
                "method": "semantic",
            }
        )
    return results


def search_keyword(index: bm25s.BM25, df: pd.DataFrame, query: str, top_k: int):
    tokens = bm25s.tokenize(query, stopwords="en")
    indices, scores = index.retrieve(tokens, k=top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        row = df.iloc[int(idx)]
        results.append(
            {
                "id": int(idx),
                "title": row["Title"],
                "tags": str(row["Tags"]),
                "score": float(score),
                "rank": rank,
                "method": "keyword",
            }
        )
    return results
