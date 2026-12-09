"""Batched FAISS search.

A flat index scans every vector for every query. That scan is memory-bound
(45k x 384 float32 is about 69 MB), so searching several queries in one call
shares the pass over the data and is far cheaper per query than one call each.

`await searcher.search(vec, k)` -> (scores[:k], indices[:k]) for that one query.
Concurrent callers are grouped by a MicroBatcher. Callers may ask for different
k; the batch searches with the largest k and each caller gets its own slice
(a flat index returns results sorted, so the first k are the top k).
"""

import numpy as np

from lib.micro_batcher import MicroBatcher


class BatchedFaissSearch:
    def __init__(self, index, max_batch_size: int = 32, max_wait_ms: float = 1.0):
        self._index = index
        self._batcher = MicroBatcher(
            self._search_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            name="faiss",
        )

    async def start(self):
        await self._batcher.start()

    async def stop(self):
        await self._batcher.stop()

    async def search(self, vec: np.ndarray, k: int):
        return await self._batcher.submit((vec, int(k)))

    def stats(self) -> dict:
        return self._batcher.stats()

    def _search_batch(self, items: list[tuple[np.ndarray, int]]):
        queries = np.ascontiguousarray(
            np.stack([np.asarray(v, dtype="float32").reshape(-1) for v, _ in items])
        )
        k_max = max(k for _, k in items)
        scores, indices = self._index.search(queries, k_max)
        return [(scores[i, :k], indices[i, :k]) for i, (_, k) in enumerate(items)]
