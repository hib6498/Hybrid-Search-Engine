import os
import logging
import numpy as np
import pandas as pd
import faiss
import bm25s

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

if os.path.exists(FAISS_PATH):
    log.info("FAISS index found on disk, loading")
    faiss_index = faiss.read_index(FAISS_PATH)
    log.info(f"FAISS index loaded, total vectors: {faiss_index.ntotal}")
else:
    log.info("FAISS index not found, building FlatL2")
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, FAISS_PATH)
    log.info(f"FAISS index built and saved to {FAISS_PATH}, total vectors: {faiss_index.ntotal}")

log.info("All indexes ready")