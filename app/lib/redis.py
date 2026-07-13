import json
import logging
import re
import numpy as np
from redis.asyncio import Redis
from redis import RedisError
from redisvl.index import AsyncSearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema
from sentence_transformers import SentenceTransformer
from config.config import CACHE_TTL, SEMANTIC_THRESHOLD, EMBEDDING_DIM

log = logging.getLogger(__name__)

SCHEMA = {
    "index": {
        "name": "semantic_cache",
        "prefix": "semcache",
    },
    "fields": [
        {"name": "query", "type": "text"},
        {"name": "result", "type": "text"},
        {
            "name": "embedding",
            "type": "vector",
            "attrs": {
                "dims": EMBEDDING_DIM,
                "distance_metric": "cosine",
                "algorithm": "flat",
                "datatype": "float32",
            },
        },
    ],
}


class CacheLayer:
    def __init__(self, redis_client: Redis, model: SentenceTransformer):
        self.redis = redis_client
        self.model = model
        self.index = None

    async def init(self):
        log.info("Initialising semantic cache index")
        schema = IndexSchema.from_dict(SCHEMA)
        log.info("Initializing Async search index")
        self.index = AsyncSearchIndex(schema, redis_client=self.redis)
        log.info("Checking index exists")

        exists = await self.index.exists()

        if not exists:
            await self.index.create(overwrite=False)
            log.info("Semantic cache index created")
        else:
            log.info("Semantic cache index loaded from Redis")

    def normalise(self, query: str) -> str:
        query = query.lower().strip()
        query = re.sub(r"[^\w\s]", "", query)
        query = re.sub(r"\s+", " ", query)
        return query

    def exact_key(self, query: str, top_k: int, mode: str) -> str:
        return f"search:{mode}:{top_k}:{self.normalise(query)}"

    def _embed(self, query: str) -> np.ndarray:
        return self.model.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

    async def get_exact(self, query: str, top_k: int, mode: str):
        key = self.exact_key(query, top_k, mode)
        try:
            value = await self.redis.get(key)
            if value:
                log.info(f"Exact cache hit — {key}")
                return json.loads(value)
        except RedisError as e:
            log.warning(f"Redis exact read error — {e}")
        return None

    async def set_exact(self, query: str, top_k: int, mode: str, results: list):
        key = self.exact_key(query, top_k, mode)
        try:
            await self.redis.set(key, json.dumps(results), ex=CACHE_TTL, nx=True)
        except RedisError as e:
            log.warning(f"Redis exact write error — {e}")

    async def get_semantic(self, query: str):
        if self.index is None:
            return None
        try:
            vec = self._embed(query)

            vector_query = VectorQuery(
                vector=vec.tolist(),
                vector_field_name="embedding",
                return_fields=["query", "result", "vector_distance"],
                num_results=1,
            )

            results = await self.index.query(vector_query)

            if not results:
                return None

            top = results[0]
            # redisvl returns cosine distance — convert to similarity
            distance = float(top.get("vector_distance", 1.0))
            similarity = 1.0 - distance

            log.info(f"Semantic cache nearest similarity — {similarity:.4f}")

            if similarity >= SEMANTIC_THRESHOLD:
                log.info(f"Semantic cache hit — '{top['query']}' sim={similarity:.4f}")
                return json.loads(top["result"])

        except Exception as e:
            log.warning(f"Semantic cache read error — {e}")
        return None

    async def set_semantic(self, query: str, results: list):
        if self.index is None:
            return
        try:
            vec = self._embed(query)
            await self.index.load(
                [
                    {
                        "query": query,
                        "result": json.dumps(results),
                        "embedding": vec.tobytes(),
                    }
                ]
            )
            log.info(f"Semantic cache stored — '{query}'")
        except Exception as e:
            log.warning(f"Semantic cache write error — {e}")

    async def get(self, query: str, top_k: int, mode: str):
        result = await self.get_exact(query, top_k, mode)
        if result:
            return result, "exact"

        result = await self.get_semantic(query)
        if result:
            return result, "semantic"

        return None, None

    async def set(self, query: str, top_k: int, mode: str, results: list):
        await self.set_exact(query, top_k, mode, results)
        await self.set_semantic(query, results)

    async def clear(self):
        try:
            exact_keys = await self.redis.keys("search:*")
            if exact_keys:
                await self.redis.delete(*exact_keys)

            if self.index:
                await self.index.delete(drop=True)
                await self.index.create(overwrite=True)

            log.info(
                f"Cache cleared — {len(exact_keys)} exact keys, semantic index reset"
            )
            return len(exact_keys)
        except Exception as e:
            log.warning(f"Cache clear error — {e}")
            return 0

    async def stats(self):
        try:
            exact_count = len(await self.redis.keys("search:*"))
            info = await self.index.info() if self.index else {}
            sem_count = info.get("num_docs", 0)
            return {"exact_cached": exact_count, "semantic_cached": sem_count}
        except Exception:
            return {"exact_cached": 0, "semantic_cached": 0}
