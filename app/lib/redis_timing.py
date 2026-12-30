"""Redis client and pool that report where the time of each call goes.

`redis.pool_wait` is the time spent getting a connection, including opening one
if the pool has none ready. `redis.<COMMAND>` is the rest of the call, so a
saturated pool and a slow server can be told apart. Pipelined writes are not
broken down per command.
"""

import time
from contextvars import ContextVar

from redis.asyncio import BlockingConnectionPool, Redis

from lib.stage_timer import StageTimer

# Per task, so concurrent calls do not mix up each other's pool wait.
_pool_wait_ms: ContextVar[float] = ContextVar("redis_pool_wait_ms", default=0.0)


class TimedConnectionPool(BlockingConnectionPool):
    def __init__(self, *args, timer: StageTimer, **kwargs):
        super().__init__(*args, **kwargs)
        self._timer = timer

    async def get_connection(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return await super().get_connection(*args, **kwargs)
        finally:
            waited = (time.perf_counter() - started) * 1000
            _pool_wait_ms.set(_pool_wait_ms.get() + waited)
            self._timer.record("redis.pool_wait", waited)


class TimedRedis(Redis):
    def __init__(self, *args, timer: StageTimer, **kwargs):
        super().__init__(*args, **kwargs)
        self._timer = timer

    async def execute_command(self, *args, **options):
        _pool_wait_ms.set(0.0)
        started = time.perf_counter()
        try:
            return await super().execute_command(*args, **options)
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            self._timer.record(f"redis.{args[0]}", elapsed - _pool_wait_ms.get())
