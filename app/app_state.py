import os
import logging
from dataclasses import dataclass
import pandas as pd
import bm25s
import faiss
from sentence_transformers import SentenceTransformer
from redis.asyncio import Redis

from config.config import DATA_PATH, BM25_PATH, FAISS_PATH, SBERT_MODEL, REQUIRED_PATHS
from lib.redis import CacheLayer

log = logging.getLogger(__name__)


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
        """Reset all fields. Called from lifespan on shutdown."""
        log.info("Server shutting down — clearing state")
        self.df = self.bm25 = self.faiss_index = self.model = self.cache = None

    @staticmethod
    def _load_step(label: str, loader):
        log.info(f"Loading {label}")
        result = loader()
        log.info(f"{label} loaded")
        return result

    async def _load_cache(self):
        log.info("Connecting to Redis")
        try:
            redis_client = Redis(
                host=os.getenv("REDIS_HOST", "redis"),
                port=int(os.getenv("REDIS_PORT", 6379)),
                db=0,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )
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
