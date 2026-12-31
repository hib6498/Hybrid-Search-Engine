import os

from dotenv import find_dotenv, load_dotenv

# Load a local .env (searched upward from the current directory, so running from
# app/ finds the one in the project root). Real environment variables win over
# the file, so `FOO=1 uv run ...` in a shell still overrides it.
load_dotenv(find_dotenv(usecwd=True), override=False)


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


DATA_PATH = "./data/so_cleaned.csv"
EMB_PATH = "./output/so_embeddings.npy"
BM25_PATH = "./output/so_bm25_index"
FAISS_PATH = "./output/so_index_flat.faiss"
SBERT_MODEL = "all-MiniLM-L6-v2"
CACHE_TTL = 3600
EMBEDDING_DIM = 384
SEMANTIC_THRESHOLD = 0.92

# --- Inference settings (all overridable from .env) ---------------------
DEVICE = _env_str("DEVICE", "cpu")  # cpu | cuda | auto
USE_FP16 = _env_bool("USE_FP16", False)  # only meaningful when DEVICE=cuda
ENCODER_BACKEND = _env_str("ENCODER_BACKEND", "torch")  # torch | onnx
# File in the model's onnx/ folder. Empty picks one for the device.
ENCODER_ONNX_FILE = _env_str("ENCODER_ONNX_FILE", "")
BATCH_MAX_SIZE = _env_int("BATCH_MAX_SIZE", 32)
BATCH_MAX_WAIT_MS = _env_float("BATCH_MAX_WAIT_MS", 2.0)

# Each switch can be turned off on its own so its effect can be measured alone.
QUERY_VEC_CACHE_SIZE = _env_int("QUERY_VEC_CACHE_SIZE", 10000)  # 0 = off
# Keyword results come from term matching, so a semantically similar query does
# not necessarily have the same keyword results, and recomputing BM25 is cheap
# next to the embedding a semantic lookup needs. True makes keyword-mode
# requests use the semantic cache anyway.
KEYWORD_SEMANTIC_CACHE = _env_bool("KEYWORD_SEMANTIC_CACHE", False)

# --- Search threading (per worker) ---------------------------------------
# Threads that run FAISS and BM25 searches. 0 = min(32, cpu_count + 4).
SEARCH_THREADS = _env_int("SEARCH_THREADS", 0)
# OpenMP threads each FAISS search may use. 0 = leave the library's setting.
# Searches already run side by side, so more than one each oversubscribes the
# cores.
FAISS_NUM_THREADS = _env_int("FAISS_NUM_THREADS", 1)

# --- FAISS index ----------------------------------------------------------
# flat | flat_ip | hnsw | ivf (see lib/faiss_index.py)
FAISS_INDEX = _env_str("FAISS_INDEX", "flat")
# Higher values find more of the true neighbours and search more slowly.
FAISS_EF_SEARCH = _env_int("FAISS_EF_SEARCH", 64)  # hnsw
FAISS_NPROBE = _env_int("FAISS_NPROBE", 16)  # ivf
# Build-time settings: delete the index file and rebuild after changing one.
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
IVF_NLIST = 256

# Per-stage request timing, reported by /health. Costs two clock reads per stage.
STAGE_TIMING = _env_bool("STAGE_TIMING", True)

# --- Redis connection ---------------------------------------------------
# A cache must never be slower than the thing it protects: keep timeouts short.
REDIS_CONNECT_TIMEOUT_S = 1.0
REDIS_SOCKET_TIMEOUT_S = 0.5
# Pool size per worker process. Each in-flight Redis call holds a connection, so
# it only needs to cover the concurrency the server is run at.
REDIS_MAX_CONNECTIONS = _env_int("REDIS_MAX_CONNECTIONS", 100)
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
# Send the lock with the cache re-read, and the result write with the lock
# release, as one round trip each.
REDIS_PIPELINE = _env_bool("REDIS_PIPELINE", False)

# Vector index of the semantic cache. "flat" compares every entry, so it slows
# down as the cache fills; "hnsw" is approximate and may miss some hits.
SEMANTIC_INDEX_ALGO = _env_str("SEMANTIC_INDEX_ALGO", "flat")  # flat | hnsw
SEMANTIC_HNSW_EF_RUNTIME = _env_int("SEMANTIC_HNSW_EF_RUNTIME", 40)

LOCK_PREFIX = "lock"
LOCK_TTL_MS = 10_000  # must comfortably exceed worst-case search time
LOCK_WAIT_MAX_S = 5.0  # how long a loser waits for the winner before computing itself
LOCK_BACKOFF_BASE_S = 0.02  # first retry ceiling
LOCK_BACKOFF_CAP_S = 0.25  # retry ceiling never grows past this

# --- Stats --------------------------------------------------------------
STATS_CACHE_TTL_S = 10.0  # /health reuses the exact-key count for this long
