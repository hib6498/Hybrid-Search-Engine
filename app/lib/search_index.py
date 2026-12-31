import threading

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from faiss import METRIC_INNER_PRODUCT, Index
import bm25s

# HuggingFace fast tokenizers can raise "Already borrowed" when one model is
# encoded from several threads at once. In the app, all encoding happens on the
# BatchedEncoder's single thread, so this lock is uncontended there; it keeps
# any other caller from hitting that error.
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


def _document(df: pd.DataFrame, idx: int) -> dict:
    # Scalar access: df.iloc[idx] would build a whole Series for each result.
    return {"title": df["Title"].iat[idx], "tags": str(df["Tags"].iat[idx])}


def search_semantic(index: Index, df: pd.DataFrame, top_k: int, vec: np.ndarray):
    scores, indices = index.search(vec.reshape(1, -1), top_k)
    if index.metric_type == METRIC_INNER_PRODUCT:
        # The API reports squared L2 distance. For unit vectors that is
        # 2 - 2 * inner product, so scores mean the same for every index type.
        scores = 2.0 - 2.0 * scores
    return build_semantic_results(df, scores[0], indices[0])


def build_semantic_results(df: pd.DataFrame, scores, indices):
    """Turn one query's FAISS output (1-D scores and indices) into result dicts."""
    results = []
    for rank, (score, idx) in enumerate(zip(scores, indices)):
        if idx == -1:
            continue
        results.append(
            {
                "id": int(idx),
                **_document(df, int(idx)),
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
        results.append(
            {
                "id": int(idx),
                **_document(df, int(idx)),
                "score": float(score),
                "rank": rank,
                "method": "keyword",
            }
        )
    return results
