"""Building, locating and tuning the FAISS index for each supported type.

    flat     exact search by L2 distance
    flat_ip  exact search by inner product
    hnsw     graph search; approximate, tuned by efSearch
    ivf      searches the closest clusters only; approximate, tuned by nprobe
"""

import faiss
import numpy as np

from config.config import (
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    IVF_NLIST,
)

INDEX_FILES = {
    "flat": "so_index_flat.faiss",
    "flat_ip": "so_index_flat_ip.faiss",
    "hnsw": "so_index_hnsw.faiss",
    "ivf": "so_index_ivf.faiss",
}


def build_index(kind: str, embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatL2(dim)
    elif kind == "flat_ip":
        index = faiss.IndexFlatIP(dim)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, HNSW_M)
        index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    elif kind == "ivf":
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, IVF_NLIST)
        index.train(embeddings)
    else:
        raise ValueError(f"unknown index type {kind!r}; use one of {list(INDEX_FILES)}")
    index.add(embeddings)
    return index


def set_search_params(index: faiss.Index, ef_search: int, nprobe: int) -> None:
    """Apply the speed / recall setting that matches the index type, if any."""
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe
