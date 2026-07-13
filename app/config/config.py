DATA_PATH   = "./data/so_cleaned.csv"
EMB_PATH    = "./output/so_embeddings.npy"
BM25_PATH   = "./output/so_bm25_index"
FAISS_PATH  = "./output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"
CACHE_TTL   = 3600
EMBEDDING_DIM = 384
SEMANTIC_THRESHOLD = 0.92

REQUIRED_PATHS = [DATA_PATH, EMB_PATH, BM25_PATH, FAISS_PATH]