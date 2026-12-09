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

REQUIRED_PATHS = [DATA_PATH, EMB_PATH, BM25_PATH, FAISS_PATH]

# --- Inference settings (all overridable from .env) ---------------------
# ENCODER_BACKEND only supports "torch"; any other value fails fast at startup.
ENCODER_BACKEND = _env_str("ENCODER_BACKEND", "torch")  # torch | onnx | onnx-int8
DEVICE = _env_str("DEVICE", "cpu")  # cpu | cuda | auto
USE_FP16 = _env_bool("USE_FP16", False)  # only meaningful when DEVICE=cuda
BATCH_MAX_SIZE = _env_int("BATCH_MAX_SIZE", 32)
BATCH_MAX_WAIT_MS = _env_float("BATCH_MAX_WAIT_MS", 2.0)

# Optimisation switches. Each one can be turned off independently so its effect
# can be measured on its own.
QUERY_VEC_CACHE_SIZE = _env_int("QUERY_VEC_CACHE_SIZE", 10000)  # 0 = off
# Off by default: under concurrent load it adds a second queue in front of the
# search and made tail latency worse than searching per request.
FAISS_BATCHING = _env_bool("FAISS_BATCHING", False)
FAISS_BATCH_MAX_WAIT_MS = _env_float("FAISS_BATCH_MAX_WAIT_MS", 1.0)
# FAISS switches to a matrix-multiply search only for batches >= 20 queries.
# Set e.g. 4 to use it for smaller batches too. 0 = leave FAISS's default.
FAISS_BLAS_THRESHOLD = _env_int("FAISS_BLAS_THRESHOLD", 0)
# False = keyword-mode requests use the exact cache only and never embed the query.
KEYWORD_SEMANTIC_CACHE = _env_bool("KEYWORD_SEMANTIC_CACHE", True)

# CPython lets a thread that is waiting for the GIL take it only when the
# running thread yields, by default every 5 ms. With many short jobs spread
# over worker threads those waits add up. A shorter interval trades a little
# extra switching for lower wait. 0 leaves the interpreter default untouched.
PYTHON_SWITCH_INTERVAL_MS = _env_float("PYTHON_SWITCH_INTERVAL_MS", 0.0)

# Per-stage request timing, reported by /health. Costs two clock reads per stage.
STAGE_TIMING = _env_bool("STAGE_TIMING", True)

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
