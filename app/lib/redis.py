import asyncio
import hashlib
import json
import logging
import random
import re
import time
import uuid
from typing import Awaitable, Callable

import numpy as np
from redis.asyncio import Redis
from redis import RedisError
from redisvl.index import AsyncSearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Num, Tag
from redisvl.schema import IndexSchema

from config.config import (
    CACHE_TTL,
    CB_COOLDOWN_S,
    CB_FAILURE_THRESHOLD,
    EMBEDDING_DIM,
    LEGACY_SEMANTIC_INDEX_NAME,
    LOCK_BACKOFF_BASE_S,
    LOCK_BACKOFF_CAP_S,
    LOCK_PREFIX,
    LOCK_TTL_MS,
    LOCK_WAIT_MAX_S,
    SEMANTIC_INDEX_NAME,
    SEMANTIC_PREFIX,
    SEMANTIC_THRESHOLD,
    STATS_CACHE_TTL_S,
    KEYWORD_SEMANTIC_CACHE,
    REDIS_PIPELINE,
    SEMANTIC_HNSW_EF_RUNTIME,
    SEMANTIC_INDEX_ALGO,
)
from lib.batch_encoder import BatchedEncoder
from lib.stage_timer import StageTimer

log = logging.getLogger(__name__)

def semantic_index_names() -> tuple[str, str]:
    """(index name, key prefix). Each algorithm gets its own, so switching never
    reuses an index built the other way."""
    if SEMANTIC_INDEX_ALGO == "flat":
        return SEMANTIC_INDEX_NAME, SEMANTIC_PREFIX
    # Not an extension of SEMANTIC_PREFIX, or the flat index would pick up
    # these documents too.
    return f"{SEMANTIC_INDEX_NAME}_hnsw", "scache_hnsw"


def semantic_schema() -> dict:
    if SEMANTIC_INDEX_ALGO not in ("flat", "hnsw"):
        raise ValueError("SEMANTIC_INDEX_ALGO must be flat or hnsw")
    name, prefix = semantic_index_names()
    vector = {
        "dims": EMBEDDING_DIM,
        "distance_metric": "cosine",
        "algorithm": SEMANTIC_INDEX_ALGO,
        "datatype": "float32",
    }
    if SEMANTIC_INDEX_ALGO == "hnsw":
        vector.update(m=16, ef_construction=200, ef_runtime=SEMANTIC_HNSW_EF_RUNTIME)
    return {
        "index": {"name": name, "prefix": prefix},
        "fields": [
            {"name": "query", "type": "text"},
            {"name": "result", "type": "text"},
            # Cached results depend on these, so the vector search filters on them.
            {"name": "mode", "type": "tag"},
            {"name": "top_k", "type": "numeric"},
            {"name": "embedding", "type": "vector", "attrs": vector},
        ],
    }


# Compare-and-delete: only the lock's owner may release it. Without this, a slow
# holder whose lock already expired would delete the *next* holder's lock.
_RELEASE_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""


class CacheLayer:
    def __init__(
        self,
        redis_client: Redis,
        encoder: BatchedEncoder,
        timer: StageTimer | None = None,
    ):
        self.redis = redis_client
        self.encoder = encoder
        self.timer = timer or StageTimer(enabled=False)
        self.index = None
        self._release_script = redis_client.register_script(_RELEASE_LUA)

        # circuit breaker state (per worker process)
        self._failures = 0
        self._open_until = 0.0

        # fire-and-forget tasks (semantic writes); strong refs so they aren't GC'd
        self._bg: set[asyncio.Task] = set()

        # /health stats memo
        self._stats_memo: tuple[float, dict] | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def init(self):
        log.info("Initialising semantic cache index")
        schema = IndexSchema.from_dict(semantic_schema())
        self.index = AsyncSearchIndex(schema, redis_client=self.redis)

        # Entries under the legacy index name lack the TTL, mode and top_k fields this
        # schema relies on, so the legacy index is dropped together with its
        # documents (they would otherwise linger forever) instead of being migrated.
        try:
            await self.redis.execute_command(
                "FT.DROPINDEX", LEGACY_SEMANTIC_INDEX_NAME, "DD"
            )
            log.info("Dropped legacy semantic cache index")
        except Exception:
            pass  # not present — nothing to migrate

        if not await self.index.exists():
            try:
                await self.index.create(overwrite=False)
                log.info("Semantic cache index created")
            except Exception:
                # Workers start together, so another one may have created it
                # between the check and the create.
                if not await self.index.exists():
                    raise
        else:
            log.info("Semantic cache index loaded from Redis")

    async def close(self):
        """Flush pending background writes and close the Redis pool."""
        if self._bg:
            await asyncio.wait(list(self._bg), timeout=2)
        try:
            closer = getattr(self.redis, "aclose", None) or self.redis.close
            await closer()
            await self.redis.connection_pool.disconnect()
        except Exception as e:
            log.warning(f"Redis close error — {e}")

    # ------------------------------------------------------------------ #
    # Circuit breaker                                                     #
    # ------------------------------------------------------------------ #

    def _redis_allowed(self) -> bool:
        return time.monotonic() >= self._open_until

    def _redis_ok(self):
        self._failures = 0

    def _redis_failed(self, err: Exception):
        self._failures += 1
        if self._failures >= CB_FAILURE_THRESHOLD:
            self._open_until = time.monotonic() + CB_COOLDOWN_S
            # After the cooldown a single failure re-opens the breaker.
            self._failures = CB_FAILURE_THRESHOLD - 1
            log.warning(f"Redis circuit open for {CB_COOLDOWN_S}s — last error: {err}")

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    # ------------------------------------------------------------------ #
    # Keys + embedding                                                    #
    # ------------------------------------------------------------------ #

    def normalise(self, query: str) -> str:
        query = query.lower().strip()
        query = re.sub(r"[^\w\s]", "", query)
        query = re.sub(r"\s+", " ", query)
        return query

    def exact_key(self, query: str, top_k: int, mode: str) -> str:
        return f"search:{mode}:{top_k}:{self.normalise(query)}"

    def lock_key(self, query: str, top_k: int, mode: str) -> str:
        return f"{LOCK_PREFIX}:{self.exact_key(query, top_k, mode)}"

    def semantic_key(self, query: str, top_k: int, mode: str) -> str:
        # Stable per (query, mode, top_k): rewriting overwrites instead of piling up.
        digest = hashlib.sha1(self.exact_key(query, top_k, mode).encode()).hexdigest()
        return f"{semantic_index_names()[1]}:{digest}"

    async def _embed_async(self, query: str) -> np.ndarray | None:
        """Embed once per request; the encoder batches concurrent requests."""
        try:
            return await self.encoder.encode(query)
        except Exception as e:
            log.warning(f"Embedding error — {e}")
            return None

    # ------------------------------------------------------------------ #
    # Exact tier                                                          #
    # ------------------------------------------------------------------ #

    async def get_exact(self, query: str, top_k: int, mode: str):
        if not self._redis_allowed():
            return None
        key = self.exact_key(query, top_k, mode)
        try:
            value = await self.redis.get(key)
            self._redis_ok()
            if value:
                log.debug(f"Exact cache hit — {key}")
                return json.loads(value)
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis exact read error — {e}")
        except ValueError as e:
            log.warning(f"Corrupt exact cache entry — {key} — {e}")
        return None

    async def set_exact(self, query: str, top_k: int, mode: str, results: list):
        if not self._redis_allowed():
            return
        key = self.exact_key(query, top_k, mode)
        try:
            await self.redis.set(key, json.dumps(results), ex=CACHE_TTL, nx=True)
            self._redis_ok()
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis exact write error — {e}")

    # ------------------------------------------------------------------ #
    # Semantic tier                                                       #
    # ------------------------------------------------------------------ #

    async def get_semantic(self, vec: np.ndarray, top_k: int, mode: str):
        if self.index is None or not self._redis_allowed():
            return None
        try:
            vector_query = VectorQuery(
                vector=vec.tolist(),
                vector_field_name="embedding",
                return_fields=["query", "result", "vector_distance"],
                num_results=1,
                # Only reuse an entry produced by the same mode and top_k.
                filter_expression=(Tag("mode") == mode) & (Num("top_k") == top_k),
            )

            results = await self.index.query(vector_query)
            self._redis_ok()

            if not results:
                return None

            top = results[0]
            # redisvl returns cosine distance — convert to similarity
            distance = float(top.get("vector_distance", 1.0))
            similarity = 1.0 - distance

            log.debug(f"Semantic cache nearest similarity — {similarity:.4f}")

            if similarity >= SEMANTIC_THRESHOLD:
                log.debug(f"Semantic cache hit — '{top['query']}' sim={similarity:.4f}")
                return json.loads(top["result"])

        except Exception as e:
            self._redis_failed(e)
            log.warning(f"Semantic cache read error — {e}")
        return None

    async def set_semantic(
        self,
        query: str,
        top_k: int,
        mode: str,
        results: list,
        vec: np.ndarray | None,
    ):
        if self.index is None or vec is None or not self._redis_allowed():
            return
        try:
            await self.index.load(
                [
                    {
                        "query": query,
                        "result": json.dumps(results),
                        "mode": mode,
                        "top_k": top_k,
                        "embedding": vec.tobytes(),
                    }
                ],
                keys=[self.semantic_key(query, top_k, mode)],
                ttl=CACHE_TTL,  # semantic entries expire together with the exact ones
            )
            self._redis_ok()
            log.debug(f"Semantic cache stored — '{query}'")
        except Exception as e:
            self._redis_failed(e)
            log.warning(f"Semantic cache write error — {e}")

    # ------------------------------------------------------------------ #
    # Stampede guard: one request per key computes, everyone else waits   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _backoff_delay(attempt: int) -> float:
        """Exponential backoff with 'equal jitter'.

        The ceiling doubles per attempt up to LOCK_BACKOFF_CAP_S. We sleep for
        half the ceiling plus a random amount up to the other half, so waiters
        spread out (jitter) but never spin at ~0s (which pure full-jitter can do).
        """
        ceiling = min(LOCK_BACKOFF_CAP_S, LOCK_BACKOFF_BASE_S * (2**attempt))
        return ceiling / 2 + random.uniform(0, ceiling / 2)

    async def _acquire_lock(self, lock_key: str, token: str) -> bool | None:
        """True = acquired, False = held by someone else, None = Redis unusable."""
        if not self._redis_allowed():
            return None
        try:
            acquired = bool(
                await self.redis.set(lock_key, token, nx=True, px=LOCK_TTL_MS)
            )
            self._redis_ok()
            return acquired
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis lock acquire error — {e}")
            return None

    async def _lock_and_read(self, lock_key: str, token: str, key: str):
        """Try the lock and re-read the cache in one round trip.

        Returns (acquired, results). `acquired` is None if Redis is unusable.
        """
        if not self._redis_allowed():
            return None, None
        try:
            async with self.redis.pipeline(transaction=False) as pipe:
                pipe.set(lock_key, token, nx=True, px=LOCK_TTL_MS)
                pipe.get(key)
                locked, value = await pipe.execute()
            self._redis_ok()
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis lock acquire error — {e}")
            return None, None
        try:
            return bool(locked), json.loads(value) if value else None
        except ValueError as e:
            log.warning(f"Corrupt exact cache entry — {key} — {e}")
            return bool(locked), None

    async def _write_and_release(
        self, key: str, results: list, lock_key: str, token: str
    ):
        """Store the results and release the lock in one round trip, in that
        order, so a waiter never sees the lock gone before the results exist."""
        if not self._redis_allowed():
            return  # the lock TTL will free it
        try:
            async with self.redis.pipeline(transaction=False) as pipe:
                pipe.set(key, json.dumps(results), ex=CACHE_TTL, nx=True)
                # Plain EVAL: a registered script would cost the pipeline an
                # extra round trip to check that the server has it.
                pipe.eval(_RELEASE_LUA, 1, lock_key, token)
                await pipe.execute()
            self._redis_ok()
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis write and release error — {e}")

    async def _release_lock(self, lock_key: str, token: str):
        if not self._redis_allowed():
            return  # the lock TTL will free it
        try:
            await self._release_script(keys=[lock_key], args=[token])
            self._redis_ok()
        except RedisError as e:
            self._redis_failed(e)
            log.warning(f"Redis lock release error — {e}")

    async def _set_semantic_timed(self, *args):
        # The semantic write runs in the background, so time it where it runs.
        with self.timer.measure("cache.semantic_write"):
            await self.set_semantic(*args)

    async def _compute_timed(self, compute, vec) -> list:
        with self.timer.measure("cache.compute"):
            return await compute(vec)

    async def get_or_compute(
        self,
        query: str,
        top_k: int,
        mode: str,
        compute: Callable[[np.ndarray | None], Awaitable[list]],
    ):
        """Two-tier cache lookup with a single-flight guard on the miss path.

        `compute(vec)` receives the query embedding (or None if the semantic
        tier is unavailable) so the model is only run once per request.

        Returns (results, cache_type): "exact" / "semantic" for a normal hit,
        "coalesced" if we waited on another request's computation (or it
        finished just before we took the lock), None if *this* request ran
        `compute()` itself.

        On a miss exactly one request (across all workers) wins
        `SET lock:<key> <token> NX PX <ttl>` and computes. Losers poll the exact
        cache with exponential backoff + jitter instead of hitting the search
        backend. Redis trouble or a wait timeout fails open: the request just
        computes by itself, so the guard can never take search down.
        """
        if not self._redis_allowed():  # circuit open — don't touch Redis at all
            return await self._compute_timed(compute, None), None

        with self.timer.measure("cache.exact_lookup"):
            cached = await self.get_exact(query, top_k, mode)
        if cached is not None:
            return cached, "exact"

        # Keyword mode can skip the embedding (and the semantic tier) entirely.
        use_vec = self.index is not None and (
            mode != "keyword" or KEYWORD_SEMANTIC_CACHE
        )
        vec = None
        if use_vec:
            with self.timer.measure("cache.embed"):
                vec = await self._embed_async(query)
        if vec is not None:
            with self.timer.measure("cache.semantic_lookup"):
                cached = await self.get_semantic(vec, top_k, mode)
            if cached is not None:
                return cached, "semantic"

        lock_key = self.lock_key(query, top_k, mode)
        token = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        deadline = loop.time() + LOCK_WAIT_MAX_S
        attempt = 0

        while True:
            current = None
            with self.timer.measure("cache.lock_acquire"):
                if REDIS_PIPELINE:
                    acquired, current = await self._lock_and_read(
                        lock_key, token, self.exact_key(query, top_k, mode)
                    )
                else:
                    acquired = await self._acquire_lock(lock_key, token)

            if acquired is None:  # Redis is unhealthy — don't block on it
                return await self._compute_timed(compute, vec), None

            if acquired:
                released = False
                try:
                    # Double-check: the previous holder may have populated the
                    # cache between our miss and us taking the lock.
                    if REDIS_PIPELINE:
                        cached = current
                    else:
                        with self.timer.measure("cache.exact_recheck"):
                            cached = await self.get_exact(query, top_k, mode)
                    if cached is not None:
                        return cached, "coalesced"

                    results = await self._compute_timed(compute, vec)
                    # Exact write happens under the lock so waiters can see it
                    # the moment we release. The semantic write is off the
                    # latency path.
                    with self.timer.measure("cache.exact_write"):
                        if REDIS_PIPELINE:
                            await self._write_and_release(
                                self.exact_key(query, top_k, mode),
                                results,
                                lock_key,
                                token,
                            )
                            released = True
                        else:
                            await self.set_exact(query, top_k, mode, results)
                    self._spawn(
                        self._set_semantic_timed(query, top_k, mode, results, vec)
                    )
                    return results, None
                finally:
                    if not released:
                        with self.timer.measure("cache.lock_release"):
                            await self._release_lock(lock_key, token)

            # Someone else is computing this key — back off, then re-check.
            with self.timer.measure("cache.lock_backoff"):
                await asyncio.sleep(self._backoff_delay(attempt))
            attempt += 1

            with self.timer.measure("cache.waiter_poll"):
                cached = await self.get_exact(query, top_k, mode)
            if cached is not None:
                return cached, "coalesced"

            if loop.time() >= deadline:
                log.warning(
                    f"Lock wait exceeded {LOCK_WAIT_MAX_S}s — computing without lock — {lock_key}"
                )
                results = await self._compute_timed(compute, vec)
                with self.timer.measure("cache.exact_write"):
                    await self.set_exact(query, top_k, mode, results)
                self._spawn(self._set_semantic_timed(query, top_k, mode, results, vec))
                return results, None

    # ------------------------------------------------------------------ #
    # Admin                                                               #
    # ------------------------------------------------------------------ #

    async def clear(self):
        try:
            # SCAN + UNLINK instead of KEYS + DEL: KEYS is O(N) and blocks all of Redis.
            cleared = 0
            batch: list[str] = []
            async for key in self.redis.scan_iter(match="search:*", count=500):
                batch.append(key)
                if len(batch) >= 500:
                    await self.redis.unlink(*batch)
                    cleared += len(batch)
                    batch = []
            if batch:
                await self.redis.unlink(*batch)
                cleared += len(batch)

            if self.index:
                await self.index.delete(drop=True)
                await self.index.create(overwrite=True)

            self._stats_memo = None
            log.info(f"Cache cleared — {cleared} exact keys, semantic index reset")
            return cleared
        except Exception as e:
            log.warning(f"Cache clear error — {e}")
            return 0

    async def stats(self):
        # /health is polled constantly; counting keys is O(N), so memoise it.
        now = time.monotonic()
        if self._stats_memo and now - self._stats_memo[0] < STATS_CACHE_TTL_S:
            return self._stats_memo[1]
        try:
            exact_count = 0
            async for _ in self.redis.scan_iter(match="search:*", count=1000):
                exact_count += 1
            info = await self.index.info() if self.index else {}
            sem_count = info.get("num_docs", 0)
            value = {"exact_cached": exact_count, "semantic_cached": sem_count}
            self._stats_memo = (now, value)
            return value
        except Exception:
            return {"exact_cached": 0, "semantic_cached": 0}
