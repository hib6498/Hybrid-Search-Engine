DATA_PATH = "./data/so_cleaned.csv"
EMB_PATH = "./output/so_embeddings.npy"
BM25_PATH = "./output/so_bm25_index"
FAISS_PATH = "./output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"
CACHE_TTL = 3600
EMBEDDING_DIM = 384
SEMANTIC_THRESHOLD = 0.92

REQUIRED_PATHS = [DATA_PATH, EMB_PATH, BM25_PATH, FAISS_PATH]

# --- Redis connection ---------------------------------------------------
# A cache must never be slower than the thing it protects: keep timeouts short.
REDIS_CONNECT_TIMEOUT_S = 1.0
REDIS_SOCKET_TIMEOUT_S = 0.5
REDIS_MAX_CONNECTIONS = 100  # per worker process
REDIS_POOL_WAIT_S = 1.0  # how long a request waits for a free pooled connection

# --- Circuit breaker (per worker) -----------------------------------------
# After this many consecutive Redis failures, skip Redis entirely for a while.
CB_FAILURE_THRESHOLD = 5
CB_COOLDOWN_S = 5.0

# --- Semantic cache -----------------------------------------------------
SEMANTIC_INDEX_NAME = "semantic_cache_v2"
SEMANTIC_PREFIX = "scache_v2"  # must not start with the legacy "semcache" prefix
LEGACY_SEMANTIC_INDEX_NAME = "semantic_cache"  # dropped (with its docs) on startup

# --- Cache-stampede guard (distributed single-flight lock) --------------
LOCK_PREFIX = "lock"
LOCK_TTL_MS = 10_000  # must comfortably exceed worst-case search time
LOCK_WAIT_MAX_S = 5.0  # how long a loser waits for the winner before computing itself
LOCK_BACKOFF_BASE_S = 0.02  # first retry ceiling
LOCK_BACKOFF_CAP_S = 0.25  # retry ceiling never grows past this

# --- Stats --------------------------------------------------------------
STATS_CACHE_TTL_S = 10.0  # /health reuses the exact-key count for this long
