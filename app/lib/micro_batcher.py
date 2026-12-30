"""Generic async micro-batcher.

Callers `await batcher.submit(item)` and get their own result back. A single
background task groups items that arrive close together and runs
`process_fn(list_of_items)` ONCE for the whole group, on one dedicated thread.

Used for query embeddings (BatchedEncoder), which are much cheaper per item when done in bulk.

Behaviour:
* A batch closes at `max_batch_size` items or `max_wait_ms` after its first
  item, whichever comes first. Items already queued are taken without waiting.
  With max_wait_ms = 0 you still get batching under load: items pile up while
  the worker thread is busy and are picked up together.
* One worker thread => the wrapped function is never called concurrently.
* `key_fn` (optional): items with the same key inside one batch are processed
  once and the result is shared.
* If process_fn raises, every caller in that batch gets the exception.
  Cancelled callers are skipped. stop() fails pending callers instead of
  leaving them hanging.
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Hashable, Sequence

from lib.stage_timer import StageTimer

log = logging.getLogger(__name__)


class MicroBatcher:
    def __init__(
        self,
        process_fn: Callable[[list], Sequence],
        max_batch_size: int = 32,
        max_wait_ms: float = 2.0,
        key_fn: Callable[[Any], Hashable] | None = None,
        name: str = "batcher",
        monitor_lag: bool = False,
        timer: StageTimer | None = None,
    ):
        self._process_fn = process_fn
        self._max_batch = max(1, int(max_batch_size))
        self._max_wait_s = max(0.0, float(max_wait_ms)) / 1000.0
        self._key_fn = key_fn
        self._name = name
        self._monitor_lag = monitor_lag
        self._timer = timer or StageTimer(enabled=False)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._lag_task: asyncio.Task | None = None
        self._inflight: list[asyncio.Future] = []

        # counters (exposed through stats() and /health)
        self._batches = 0
        self._items = 0
        self._unique_items = 0
        self._max_seen = 0
        self._roundtrip_ms = 0.0  # batch dispatch -> result back on the event loop
        self._thread_ms = 0.0  # time inside process_fn on the worker thread
        self._failed_batches = 0

        # event-loop health: how late does a 50 ms timer fire?
        self._lag_ema_ms = 0.0
        self._lag_max_ms = 0.0
        self._lag_samples = 0
        self._lag_over_20ms = 0

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def start(self):
        """Call from inside the running event loop."""
        if self._task is not None:
            return
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._run(), name=f"{self._name}-batcher")
        if self._monitor_lag:
            self._lag_task = asyncio.create_task(
                self._monitor(), name=f"{self._name}-loop-lag"
            )
        log.info(
            f"{self._name} batcher started — max_batch={self._max_batch}, "
            f"max_wait={self._max_wait_s * 1000:.1f} ms"
        )

    async def stop(self):
        task, self._task = self._task, None
        lag_task, self._lag_task = self._lag_task, None
        for t in (task, lag_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        closing = RuntimeError(f"{self._name} batcher is shutting down")
        for fut in self._inflight:
            if not fut.done():
                fut.set_exception(closing)
        self._inflight = []
        if self._queue is not None:
            while not self._queue.empty():
                _, fut, _ = self._queue.get_nowait()
                if not fut.done():
                    fut.set_exception(closing)
        self._queue = None
        self._executor.shutdown(wait=False)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    async def submit(self, item):
        if self._queue is None:
            raise RuntimeError(f"{self._name} batcher is not started")
        fut = asyncio.get_running_loop().create_future()
        submitted = time.perf_counter()
        self._queue.put_nowait((item, fut, submitted))
        result, process_started, process_ended = await fut
        self._timer.record(
            f"{self._name}.queue_wait", (process_started - submitted) * 1000
        )
        self._timer.record(
            f"{self._name}.return_wait", (time.perf_counter() - process_ended) * 1000
        )
        return result

    def reset_stats(self):
        self._batches = self._items = self._unique_items = 0
        self._max_seen = self._failed_batches = 0
        self._roundtrip_ms = self._thread_ms = 0.0
        self._lag_ema_ms = self._lag_max_ms = 0.0
        self._lag_samples = self._lag_over_20ms = 0

    def stats(self) -> dict:
        batches = self._batches or 1
        calls = (self._batches + self._failed_batches) or 1
        out = {
            "batches": self._batches,
            "items": self._items,
            "avg_batch_size": round(self._items / batches, 2),
            "max_batch_size_seen": self._max_seen,
            "deduped_items": self._items - self._unique_items,
            # time inside process_fn, measured on the worker thread
            "avg_process_ms": round(self._thread_ms / calls, 2),
            # same call as seen from the event loop (thread hand-off + loop wake-up)
            "avg_roundtrip_ms": round(self._roundtrip_ms / batches, 2),
            "failed_batches": self._failed_batches,
        }
        if self._monitor_lag:
            out.update(
                {
                    "loop_lag_recent_ms": round(self._lag_ema_ms, 1),
                    "loop_lag_max_ms": round(self._lag_max_ms, 1),
                    "loop_lag_samples_over_20ms": self._lag_over_20ms,
                    "loop_lag_samples": self._lag_samples,
                }
            )
        return out

    # ------------------------------------------------------------------ #
    # Internals                                                           #
    # ------------------------------------------------------------------ #

    def _timed_process(self, items: list):
        started = time.perf_counter()
        try:
            results = self._process_fn(items)
        finally:
            ended = time.perf_counter()
            self._thread_ms += (ended - started) * 1000
            self._timer.record(f"{self._name}.inference", (ended - started) * 1000)
        return results, started, ended

    async def _monitor(self, interval: float = 0.05):
        loop = asyncio.get_running_loop()
        while True:
            t = loop.time()
            await asyncio.sleep(interval)
            lag_ms = max(0.0, loop.time() - t - interval) * 1000
            self._lag_samples += 1
            self._lag_ema_ms = 0.9 * self._lag_ema_ms + 0.1 * lag_ms
            self._lag_max_ms = max(self._lag_max_ms, lag_ms)
            if lag_ms > 20:
                self._lag_over_20ms += 1

    async def _next_batch(self) -> list[tuple[Any, asyncio.Future, float]]:
        loop = asyncio.get_running_loop()
        batch = [await self._queue.get()]
        deadline = loop.time() + self._max_wait_s
        while len(batch) < self._max_batch:
            try:  # take whatever is already waiting, no delay
                batch.append(self._queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        return batch

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._next_batch()

            # callers that were cancelled (client went away) need no result
            live = [(item, fut) for item, fut, _ in batch if not fut.done()]
            if not live:
                continue
            self._inflight = [fut for _, fut in live]

            # group identical items (if a key function was given)
            if self._key_fn is None:
                unique = [item for item, _ in live]
                waiters = [[fut] for _, fut in live]
            else:
                groups: dict[Hashable, tuple[Any, list[asyncio.Future]]] = {}
                for item, fut in live:
                    key = self._key_fn(item)
                    if key in groups:
                        groups[key][1].append(fut)
                    else:
                        groups[key] = (item, [fut])
                unique = [item for item, _ in groups.values()]
                waiters = [futs for _, futs in groups.values()]

            started = time.perf_counter()
            try:
                results, process_started, process_ended = await loop.run_in_executor(
                    self._executor, self._timed_process, unique
                )
                if len(results) != len(unique):
                    raise RuntimeError(
                        f"{self._name}: process_fn returned {len(results)} "
                        f"results for {len(unique)} items"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._failed_batches += 1
                log.warning(f"{self._name} batch failed ({len(unique)} items) — {e}")
                for fut in self._inflight:
                    if not fut.done():
                        fut.set_exception(e)
                self._inflight = []
                continue

            self._batches += 1
            self._items += len(live)
            self._unique_items += len(unique)
            self._max_seen = max(self._max_seen, len(live))
            self._roundtrip_ms += (time.perf_counter() - started) * 1000

            for result, futs in zip(results, waiters):
                for fut in futs:
                    if not fut.done():
                        fut.set_result((result, process_started, process_ended))
            self._inflight = []
