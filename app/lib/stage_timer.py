"""Per-stage wall-clock timing for the request path.

Latency seen by a client is the sum of many small steps (cache lookups, the
embedding, the search, cache writes, framework overhead). Averages and tail
percentiles per step show which one actually dominates, instead of guessing
from the end-to-end number.

Durations are wall-clock, so a step that includes an `await` also includes any
time the event loop spent running other requests before resuming it. A step
that is slow here but fast when benchmarked alone points at queuing or
contention rather than at the work itself.

`avg_ms` covers every sample since start; the percentiles and max cover only
the most recent `window` samples, which keeps memory bounded.
"""

import threading
import time
from collections import deque
from contextlib import contextmanager


class StageTimer:
    def __init__(self, enabled: bool = True, window: int = 5000):
        self.enabled = enabled
        self._window = window
        self._recent: dict[str, deque] = {}
        self._count: dict[str, int] = {}
        self._total_ms: dict[str, float] = {}
        # Stages can be recorded from worker threads as well as the event loop;
        # the lock keeps the first-sample setup and the running totals consistent.
        self._lock = threading.Lock()

    @contextmanager
    def measure(self, stage: str):
        if not self.enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - started) * 1000)

    def record(self, stage: str, ms: float):
        if not self.enabled:
            return
        with self._lock:
            recent = self._recent.get(stage)
            if recent is None:
                recent = self._recent[stage] = deque(maxlen=self._window)
                self._count[stage] = 0
                self._total_ms[stage] = 0.0
            recent.append(ms)
            self._count[stage] += 1
            self._total_ms[stage] += ms

    def reset(self):
        with self._lock:
            self._recent.clear()
            self._count.clear()
            self._total_ms.clear()

    def snapshot(self) -> dict:
        with self._lock:
            copies = {s: (list(d), self._count[s], self._total_ms[s])
                      for s, d in self._recent.items()}
        out = {}
        for stage in sorted(copies):
            samples, count, total = copies[stage]
            ordered = sorted(samples)
            n = len(ordered)
            out[stage] = {
                "count": count,
                "avg_ms": round(total / count, 2),
                "p50_ms": round(ordered[n // 2], 2),
                "p95_ms": round(ordered[min(n - 1, int(n * 0.95))], 2),
                "max_ms": round(ordered[-1], 2),
            }
        return out


# Keys in the ASGI scope, which the handler and the middleware share.
REQUEST_STARTED = "timing.request_started"
HANDLER_DONE = "timing.handler_done"
OUTCOME = "timing.outcome"


class RequestTimingMiddleware:
    """Times a whole request inside the ASGI app: from the moment the server
    hands it over until the response has been sent.

    Compared with the latency a load-test client reports, the gap is time spent
    outside the application (network, the server's own parsing and queuing, the
    client's own scheduling). It is a plain ASGI wrapper rather than a
    BaseHTTPMiddleware because the latter adds noticeable overhead per request.
    """

    def __init__(self, app, timer: StageTimer, paths: tuple[str, ...] = ("/search",)):
        self.app = app
        self.timer = timer
        self.paths = paths

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or not self.timer.enabled
            or scope["path"] not in self.paths
        ):
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        scope[REQUEST_STARTED] = started

        async def timed_send(message):
            # Response validation and JSON encoding happen inside the framework,
            # after the handler returns and before the first message goes out.
            if message["type"] == "http.response.start" and HANDLER_DONE in scope:
                self.timer.record(
                    "http.serialize",
                    (time.perf_counter() - scope[HANDLER_DONE]) * 1000,
                )
            await send(message)

        try:
            await self.app(scope, receive, timed_send)
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            stage = "http." + scope["path"].strip("/")
            self.timer.record(stage, elapsed)
            self.timer.record(f"{stage}.{scope.get(OUTCOME, 'error')}", elapsed)
