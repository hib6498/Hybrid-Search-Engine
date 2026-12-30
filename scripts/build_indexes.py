import os
import sys
import logging
import numpy as np
import pandas as pd
import faiss
import bm25s

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from lib.faiss_index import INDEX_FILES, build_index  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

DATA_PATH   = "app/data/so_cleaned.csv"
EMB_PATH    = "app/output/so_embeddings.npy"
BM25_PATH   = "app/output/so_bm25_index"
FAISS_PATH  = "app/output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"

log.info("Loading dataset")
df = pd.read_csv(DATA_PATH).reset_index(drop=True)
log.info(f"Loaded {df.shape[0]} questions")

if os.path.exists(BM25_PATH):
    log.info("BM25 index found on disk, loading")
    bm25_index = bm25s.BM25.load(BM25_PATH, mmap=True)
    log.info("BM25 index loaded")
else:
    log.info("BM25 index not found, building")
    corpus_tokens = bm25s.tokenize(df["text"].tolist(), stopwords="en")
    bm25_index = bm25s.BM25()
    bm25_index.index(corpus_tokens)
    bm25_index.save(BM25_PATH)
    log.info(f"BM25 index built and saved to {BM25_PATH}/")

if os.path.exists(EMB_PATH):
    log.info("Embeddings found on disk, loading")
    embeddings = np.load(EMB_PATH).astype("float32")
    log.info(f"Embeddings loaded, shape: {embeddings.shape}")
else:
    log.info("Embeddings not found, encoding with SBERT")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(SBERT_MODEL)
    log.info(f"Model {SBERT_MODEL} loaded")
    embeddings = model.encode(
        df["text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")
    np.save(EMB_PATH, embeddings)
    log.info(f"Embeddings saved to {EMB_PATH}, shape: {embeddings.shape}")

for kind, filename in INDEX_FILES.items():
    path = os.path.join(os.path.dirname(FAISS_PATH), filename)
    if os.path.exists(path):
        log.info(f"FAISS {kind} index found on disk")
        continue
    log.info(f"Building FAISS {kind} index")
    faiss_index = build_index(kind, embeddings)
    faiss.write_index(faiss_index, path)
    log.info(f"Saved to {path}, total vectors: {faiss_index.ntotal}")

log.info("All indexes ready")