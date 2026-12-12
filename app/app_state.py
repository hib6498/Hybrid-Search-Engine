import os
import sys
import logging
import asyncio
from dataclasses import dataclass, field
import pandas as pd
import bm25s
import faiss
import torch
from sentence_transformers import SentenceTransformer
from redis.asyncio import BlockingConnectionPool, Redis

from config.config import (
    DATA_PATH,
    BM25_PATH,
    FAISS_PATH,
    SBERT_MODEL,
    REQUIRED_PATHS,
    REDIS_CONNECT_TIMEOUT_S,
    REDIS_SOCKET_TIMEOUT_S,
    REDIS_MAX_CONNECTIONS,
    REDIS_POOL_WAIT_S,
    ENCODER_BACKEND,
    DEVICE,
    USE_FP16,
    BATCH_MAX_SIZE,
    BATCH_MAX_WAIT_MS,
    QUERY_VEC_CACHE_SIZE,
    FAISS_BATCHING,
    FAISS_BATCH_MAX_WAIT_MS,
    FAISS_BLAS_THRESHOLD,
    STAGE_TIMING,
    PYTHON_SWITCH_INTERVAL_MS,
)
from lib.batch_encoder import BatchedEncoder
from lib.faiss_batcher import BatchedFaissSearch
from lib.redis import CacheLayer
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


def _configure_interpreter():
    if PYTHON_SWITCH_INTERVAL_MS > 0:
        sys.setswitchinterval(PYTHON_SWITCH_INTERVAL_MS / 1000)
    log.info(f"GIL switch interval — {sys.getswitchinterval() * 1000:.2f} ms")


@dataclass
class AppState:
    df: pd.DataFrame = None
    bm25: bm25s.BM25 = None
    faiss_index: faiss.Index = None
    model: SentenceTransformer = None
    encoder: BatchedEncoder | None = None
    searcher: BatchedFaissSearch | None = None
    cache: CacheLayer | None = None
    # Created with the state object (not in load) so the request-timing
    # middleware can be attached at import time; clear() leaves it alone.
    timer: StageTimer = field(default_factory=lambda: StageTimer(enabled=STAGE_TIMING))

    async def load(self):
        # called on app startup
        if not all(os.path.exists(p) for p in REQUIRED_PATHS):
            raise RuntimeError(
                "One or more indexes missing — run build_indexes.py first"
            )

        _configure_threads()
        _configure_interpreter()

        # The OpenMP thread count is a per-thread setting, so the value set on
        # this thread may not apply to the pool threads that run the searches.
        pool_threads = await asyncio.to_thread(faiss.omp_get_max_threads)
        log.info(f"FAISS OpenMP threads seen from a worker thread — {pool_threads}")

        self.df = self._load_step(
            "dataset", lambda: pd.read_csv(DATA_PATH).reset_index(drop=True)
        )
        self.bm25 = self._load_step(
            "BM25 index", lambda: bm25s.BM25.load(BM25_PATH, mmap=True)
        )
        self.faiss_index = self._load_step(
            "FAISS index", lambda: faiss.read_index(FAISS_PATH)
        )
        self._tune_faiss()
        self.model = self._load_step(
            f"SBERT model ({SBERT_MODEL})", self._load_model
        )
        self._load_step("encoder warm-up", self._warmup)
        self.encoder = BatchedEncoder(
            lambda texts: encode_batch(self.model, texts),
            max_batch_size=BATCH_MAX_SIZE,
            max_wait_ms=BATCH_MAX_WAIT_MS,
            cache_size=QUERY_VEC_CACHE_SIZE,
        )
        await self.encoder.start()
        if FAISS_BATCHING:
            self.searcher = BatchedFaissSearch(
                self.faiss_index,
                max_batch_size=BATCH_MAX_SIZE,
                max_wait_ms=FAISS_BATCH_MAX_WAIT_MS,
            )
            await self.searcher.start()
        self.cache = await self._load_cache()

        log.info("All indexes ready — accepting requests")

    def clear(self):
        """Reset all fields."""
        log.info("Server shutting down — clearing state")
        self.df = self.bm25 = self.faiss_index = self.model = None
        self.encoder = self.searcher = self.cache = None

    async def aclose(self):
        """Called from lifespan on shutdown: close Redis cleanly, then reset."""
        if self.cache is not None:
            await self.cache.close()
        if self.searcher is not None:
            await self.searcher.stop()
        if self.encoder is not None:
            await self.encoder.stop()
        self.clear()

    @staticmethod
    def _tune_faiss():
        if FAISS_BLAS_THRESHOLD > 0:
            try:
                faiss.cvar.distance_compute_blas_threshold = FAISS_BLAS_THRESHOLD
                log.info(f"FAISS BLAS threshold set to {FAISS_BLAS_THRESHOLD}")
            except Exception as e:
                log.warning(f"Could not set FAISS BLAS threshold — {e}")

    def _load_model(self) -> SentenceTransformer:
        if ENCODER_BACKEND != "torch":
            raise RuntimeError(
                f"ENCODER_BACKEND={ENCODER_BACKEND!r} is not implemented yet "
                "(only 'torch' for now)"
            )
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
            pool = BlockingConnectionPool(
                host=os.getenv("REDIS_HOST", "redis"),
                port=int(os.getenv("REDIS_PORT", 6379)),
                db=0,
                decode_responses=True,
                max_connections=REDIS_MAX_CONNECTIONS,
                timeout=REDIS_POOL_WAIT_S,
                socket_connect_timeout=REDIS_CONNECT_TIMEOUT_S,
                socket_timeout=REDIS_SOCKET_TIMEOUT_S,
            )
            redis_client = Redis(connection_pool=pool)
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
