import os
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import pandas as pd
import bm25s
import faiss
import torch
from sentence_transformers import SentenceTransformer

from config.config import (
    DATA_PATH,
    EMB_PATH,
    BM25_PATH,
    FAISS_PATH,
    FAISS_INDEX,
    FAISS_EF_SEARCH,
    FAISS_NPROBE,
    SBERT_MODEL,
    REDIS_CONNECT_TIMEOUT_S,
    REDIS_SOCKET_TIMEOUT_S,
    REDIS_MAX_CONNECTIONS,
    REDIS_POOL_WAIT_S,
    DEVICE,
    USE_FP16,
    BATCH_MAX_SIZE,
    BATCH_MAX_WAIT_MS,
    QUERY_VEC_CACHE_SIZE,
    STAGE_TIMING,
    SEARCH_THREADS,
    FAISS_NUM_THREADS,
)
from lib.batch_encoder import BatchedEncoder
from lib.faiss_index import INDEX_FILES, set_search_params
from lib.redis import CacheLayer
from lib.redis_timing import TimedConnectionPool, TimedRedis
from lib.search_index import encode_batch
from lib.stage_timer import StageTimer

log = logging.getLogger(__name__)


def _configure_threads():
    """Stop N uvicorn workers from each spawning one torch thread per core.

    Default: split the cores evenly across workers (uvicorn reads the worker
    count from WEB_CONCURRENCY). Override with TORCH_NUM_THREADS.
    """
    workers = max(1, int(os.getenv("WEB_CONCURRENCY", "1")))
    default = max(1, (os.cpu_count() or 1) // workers)
    threads = int(os.getenv("TORCH_NUM_THREADS", default))
    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    log.info(f"Compute threads per worker — {threads} (workers={workers})")

def _build_search_pool() -> ThreadPoolExecutor:
    workers = SEARCH_THREADS or min(32, (os.cpu_count() or 1) + 4)
    # OpenMP keeps the thread count per calling thread, so it has to be set from
    # inside each pool thread.
    initializer = None
    if FAISS_NUM_THREADS:
        initializer = lambda: faiss.omp_set_num_threads(FAISS_NUM_THREADS)
    log.info(f"Search threads per worker — {workers}")
    return ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="search", initializer=initializer
    )


@dataclass
class AppState:
    df: pd.DataFrame = None
    bm25: bm25s.BM25 = None
    faiss_index: faiss.Index = None
    model: SentenceTransformer = None
    encoder: BatchedEncoder | None = None
    cache: CacheLayer | None = None
    search_pool: ThreadPoolExecutor | None = None
    # Created with the state object (not in load) so the request-timing
    # middleware can be attached at import time; clear() leaves it alone.
    timer: StageTimer = field(default_factory=lambda: StageTimer(enabled=STAGE_TIMING))

    async def load(self):
        # called on app startup
        if FAISS_INDEX not in INDEX_FILES:
            raise RuntimeError(f"FAISS_INDEX must be one of {list(INDEX_FILES)}")
        faiss_path = os.path.join(os.path.dirname(FAISS_PATH), INDEX_FILES[FAISS_INDEX])
        required = [DATA_PATH, EMB_PATH, BM25_PATH, faiss_path]
        if not all(os.path.exists(p) for p in required):
            raise RuntimeError(
                "One or more indexes missing — run build_indexes.py first"
            )

        _configure_threads()

        # The OpenMP thread count is a per-thread setting, so the value set on
        # this thread may not apply to the pool threads that run the searches.
        self.search_pool = _build_search_pool()
        pool_threads = await asyncio.get_running_loop().run_in_executor(
            self.search_pool, faiss.omp_get_max_threads
        )
        log.info(f"FAISS OpenMP threads seen from a search thread — {pool_threads}")

        self.df = self._load_step(
            "dataset", lambda: pd.read_csv(DATA_PATH).reset_index(drop=True)
        )
        self.bm25 = self._load_step(
            "BM25 index", lambda: bm25s.BM25.load(BM25_PATH, mmap=True)
        )
        self.faiss_index = self._load_step(
            f"FAISS index ({FAISS_INDEX})", lambda: faiss.read_index(faiss_path)
        )
        set_search_params(self.faiss_index, FAISS_EF_SEARCH, FAISS_NPROBE)
        self.model = self._load_step(
            f"SBERT model ({SBERT_MODEL})", self._load_model
        )
        self._load_step("encoder warm-up", self._warmup)
        self.encoder = BatchedEncoder(
            lambda texts: encode_batch(self.model, texts),
            max_batch_size=BATCH_MAX_SIZE,
            max_wait_ms=BATCH_MAX_WAIT_MS,
            cache_size=QUERY_VEC_CACHE_SIZE,
            timer=self.timer,
        )
        await self.encoder.start()
        
        self.cache = await self._load_cache()

        log.info("All indexes ready — accepting requests")

    def clear(self):
        """Reset all fields."""
        log.info("Server shutting down — clearing state")
        self.df = self.bm25 = self.faiss_index = self.model = None
        self.encoder = self.cache = self.search_pool = None

    async def aclose(self):
        """Called from lifespan on shutdown: close Redis cleanly, then reset."""
        if self.cache is not None:
            await self.cache.close()
        if self.encoder is not None:
            await self.encoder.stop()
        if self.search_pool is not None:
            self.search_pool.shutdown(wait=False)
        self.clear()

    def _load_model(self) -> SentenceTransformer:
        device = DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE=cuda but torch.cuda.is_available() is False — "
                "check your CUDA build of torch, or set DEVICE=cpu in .env"
            )
        model = SentenceTransformer(SBERT_MODEL, device=device)
        fp16 = False
        if USE_FP16:
            if device.startswith("cuda"):
                model.half()
                fp16 = True
            else:
                log.warning("USE_FP16 ignored: fp16 only applies when DEVICE=cuda")
        log.info(f"Encoder device={device} fp16={fp16}")
        return model

    def _warmup(self):
        """Run a few encodes at startup so CUDA init / kernel selection and
        first-call overhead don't land on the first real users."""
        texts = [f"warm up query number {i}" for i in range(BATCH_MAX_SIZE)]
        for size in sorted({1, min(8, BATCH_MAX_SIZE), BATCH_MAX_SIZE}):
            encode_batch(self.model, texts[:size])

    @staticmethod
    def _load_step(label: str, loader):
        log.info(f"Loading {label}")
        result = loader()
        log.info(f"{label} loaded")
        return result

    async def _load_cache(self):
        log.info("Connecting to Redis")
        try:
            # Bounded pool + short timeouts: a slow Redis must degrade to "no
            # cache", not stall every request for seconds.
            pool = TimedConnectionPool(
                timer=self.timer,
                host=os.getenv("REDIS_HOST", "redis"),
                port=int(os.getenv("REDIS_PORT", 6379)),
                db=0,
                decode_responses=True,
                max_connections=REDIS_MAX_CONNECTIONS,
                timeout=REDIS_POOL_WAIT_S,
                socket_connect_timeout=REDIS_CONNECT_TIMEOUT_S,
                socket_timeout=REDIS_SOCKET_TIMEOUT_S,
            )
            redis_client = TimedRedis(connection_pool=pool, timer=self.timer)
            await redis_client.ping()
            log.info("Redis connected")
            layer = CacheLayer(redis_client, self.encoder, self.timer)
            await layer.init()
            log.info("Cache layer ready")
            return layer
        except Exception as e:
            log.warning(f"Redis unavailable — {e} — running without cache")
            return None


state = AppState()
