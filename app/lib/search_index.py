import threading

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from faiss import Index
import bm25s

# HuggingFace fast tokenizers can raise "Already borrowed" when one model is
# encoded from several threads at once. In the app, all encoding now happens on
# the BatchedEncoder's single thread, so this lock is uncontended there; it stays
# as a safety net for scripts and any direct caller of embed_query().
_ENCODE_LOCK = threading.Lock()


def encode_batch(sbert: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Encode several texts in one model call -> (n, dim) normalised float32.

    This is what the BatchedEncoder runs on its single encoder thread. The lock
    is normally uncontended; it only protects against a stray direct caller.
    """
    with _ENCODE_LOCK:
        return sbert.encode(
            texts,
            batch_size=max(1, len(texts)),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")


def embed_query(sbert: SentenceTransformer, query: str) -> np.ndarray:
    """Return a normalised float32 1-D embedding. Safe to call from any thread."""
    with _ENCODE_LOCK:
        return sbert.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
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
    return build_semantic_results(df, scores[0], indices[0])


def build_semantic_results(df: pd.DataFrame, scores, indices):
    """Turn one query's FAISS output (1-D scores and indices) into result dicts."""
    results = []
    for rank, (score, idx) in enumerate(zip(scores, indices)):
        if idx == -1:
            continue
        row = df.iloc[int(idx)]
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
    # show_progress=False: otherwise every request draws tqdm bars on stderr
    tokens = bm25s.tokenize(query, stopwords="en", show_progress=False)
    indices, scores = index.retrieve(tokens, k=top_k, show_progress=False)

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
