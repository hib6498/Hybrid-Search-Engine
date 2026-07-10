import pandas as pd
from sentence_transformers import SentenceTransformer
from faiss import Index
import bm25s


def search_semantic(
    sbert: SentenceTransformer, faiss: Index, df: pd.DataFrame, query: str, top_k: int
):
    vec = (
        sbert.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        .astype("float32")
        .reshape(1, -1)
    )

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
