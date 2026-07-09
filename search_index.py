import pandas as pd
from sentence_transformers import SentenceTransformer
from faiss import Index

def search_faiss(df: pd.DataFrame, model: SentenceTransformer, query: str, index: Index, top_k: int = 5):
    query_vec = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32").reshape(1, -1)   # FAISS expects shape (1, dim)

    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:                    # FAISS returns -1 for empty slots
            continue
        results.append((
            df.iloc[idx]["Title"],
            df.iloc[idx]["Tags"],
            round(float(score), 4)
        ))
    return results

def search_bm25(df: pd.DataFrame):
    ...