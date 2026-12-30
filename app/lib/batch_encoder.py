"""Batched query embeddings, with a small in-process vector cache.

`await encoder.encode(text)` -> normalised float32 1-D vector.

* Concurrent requests are grouped by a MicroBatcher and encoded in one model
  call on one thread, so the model is never used from two threads at once.
* An optional LRU (QUERY_VEC_CACHE_SIZE) remembers recent query -> vector. The
  Redis exact-cache key includes mode and top_k, but the embedding does not, so
  the same text asked in another mode / top_k (or after a cache TTL expiry)
  skips the model entirely. Keyed on the exact text so vectors never change.
"""

from collections import OrderedDict
from typing import Callable

import numpy as np

from lib.micro_batcher import MicroBatcher
from lib.stage_timer import StageTimer


class BatchedEncoder:
    def __init__(
        self,
        encode_fn: Callable[[list[str]], np.ndarray],
        max_batch_size: int = 32,
        max_wait_ms: float = 2.0,
        cache_size: int = 0,
        timer: StageTimer | None = None,
    ):
        """encode_fn takes a list of texts and returns an (n, dim) float32 array."""
        self._batcher = MicroBatcher(
            encode_fn,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            key_fn=lambda text: text,
            name="encoder",
            monitor_lag=True,
            timer=timer,
        )
        self._cache_size = max(0, int(cache_size))
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    async def start(self):
        await self._batcher.start()

    async def stop(self):
        await self._batcher.stop()

    def reset_stats(self):
        """Zero the counters. Cached vectors are kept."""
        self._batcher.reset_stats()
        self._hits = self._misses = 0

    async def encode(self, text: str) -> np.ndarray:
        if self._cache_size:
            hit = self._lru.get(text)
            if hit is not None:
                self._lru.move_to_end(text)
                self._hits += 1
                return hit.copy()  # callers get their own array
            self._misses += 1

        vec = np.array(await self._batcher.submit(text), dtype="float32")

        if self._cache_size:
            self._lru[text] = vec
            self._lru.move_to_end(text)
            while len(self._lru) > self._cache_size:
                self._lru.popitem(last=False)
        return vec.copy() if self._cache_size else vec

    def stats(self) -> dict:
        out = self._batcher.stats()
        # /health reports the batcher's per-batch time as the encode time
        out["avg_encode_ms"] = out.pop("avg_process_ms")
        if self._cache_size:
            total = self._hits + self._misses
            out["vec_cache"] = {
                "size": len(self._lru),
                "capacity": self._cache_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 3) if total else 0.0,
            }
        return out
