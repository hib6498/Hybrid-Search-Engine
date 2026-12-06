import os
import logging
from dataclasses import dataclass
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
)
from lib.redis import CacheLayer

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


@dataclass
class AppState:
    df: pd.DataFrame = None
    bm25: bm25s.BM25 = None
    faiss_index: faiss.Index = None
    model: SentenceTransformer = None
    cache: CacheLayer | None = None

    async def load(self):
        # called on app startup
        if not all(os.path.exists(p) for p in REQUIRED_PATHS):
            raise RuntimeError(
                "One or more indexes missing — run build_indexes.py first"
            )

        _configure_threads()

        self.df = self._load_step(
            "dataset", lambda: pd.read_csv(DATA_PATH).reset_index(drop=True)
        )
        self.bm25 = self._load_step(
            "BM25 index", lambda: bm25s.BM25.load(BM25_PATH, mmap=True)
        )
        self.faiss_index = self._load_step(
            "FAISS index", lambda: faiss.read_index(FAISS_PATH)
        )
        self.model = self._load_step(
            f"SBERT model ({SBERT_MODEL})", lambda: SentenceTransformer(SBERT_MODEL)
        )
        self.cache = await self._load_cache()

        log.info("All indexes ready — accepting requests")

    def clear(self):
        """Reset all fields."""
        log.info("Server shutting down — clearing state")
        self.df = self.bm25 = self.faiss_index = self.model = self.cache = None

    async def aclose(self):
        """Called from lifespan on shutdown: close Redis cleanly, then reset."""
        if self.cache is not None:
            await self.cache.close()
        self.clear()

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
            layer = CacheLayer(redis_client, self.model)
            await layer.init()
            log.info("Cache layer ready")
            return layer
        except Exception as e:
            log.warning(f"Redis unavailable — {e} — running without cache")
            return None


state = AppState()
