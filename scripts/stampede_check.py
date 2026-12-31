"""Checks the cache layer's concurrency behaviour without needing a running Redis.

Run from the repo root:
    uv run python scripts/stampede_check.py

Covers: single-flight lock, backoff/jitter, owner-only release, fail-open paths,
the Redis circuit breaker, SCAN-based clear(), and the memoised stats.
"""

import asyncio
import fnmatch
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))

import lib.redis as mod  # noqa: E402
from lib.redis import CacheLayer  # noqa: E402
from redis import RedisError  # noqa: E402

RESULT = [{"title": "t", "tags": "x", "score": 1.0, "method": "hybrid"}]


class FakeScript:
    def __init__(self, redis):
        self.redis = redis

    async def __call__(self, keys, args):
        # Mirrors the compare-and-delete Lua script.
        if self.redis.store_get(keys[0]) == args[0]:
            self.redis.data.pop(keys[0], None)
            return 1
        return 0


class FakeRedis:
    """Just enough of redis.asyncio.Redis for CacheLayer's lock + exact cache."""

    def __init__(self):
        self.data = {}  # key -> (value, expires_at | None)
        self.fail = False
        self.calls = 0  # get/set calls that reached "Redis"
        self.scans = 0

    def store_get(self, key):
        item = self.data.get(key)
        if item is None:
            return None
        value, exp = item
        if exp is not None and time.monotonic() >= exp:
            del self.data[key]
            return None
        return value

    def register_script(self, _lua):
        return FakeScript(self)

    async def get(self, key):
        self.calls += 1
        if self.fail:
            raise RedisError("boom")
        await asyncio.sleep(0)
        return self.store_get(key)

    async def set(self, key, value, ex=None, px=None, nx=False):
        self.calls += 1
        if self.fail:
            raise RedisError("boom")
        await asyncio.sleep(0)
        if nx and self.store_get(key) is not None:
            return None
        ttl = ex if ex is not None else (px / 1000 if px is not None else None)
        self.data[key] = (value, time.monotonic() + ttl if ttl else None)
        return True

    def pipeline(self, transaction=True):
        return FakePipeline(self)

    async def keys(self, *_a, **_k):
        raise AssertionError("KEYS must never be used")

    async def scan_iter(self, match="*", count=None):
        self.scans += 1
        for key in list(self.data):
            if fnmatch.fnmatch(key, match) and self.store_get(key) is not None:
                yield key

    async def unlink(self, *keys):
        for k in keys:
            self.data.pop(k, None)
        return len(keys)


class FakePipeline:
    """Queued commands run in order, as one round trip."""

    def __init__(self, redis):
        self.redis = redis
        self.queued = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.queued = []

    def set(self, *args, **kwargs):
        self.queued.append(lambda: self.redis.set(*args, **kwargs))

    def get(self, key):
        self.queued.append(lambda: self.redis.get(key))

    def eval(self, _lua, _numkeys, key, token):
        self.queued.append(lambda: FakeScript(self.redis)([key], [token]))

    async def execute(self):
        if self.redis.fail:
            self.redis.calls += 1
            raise RedisError("boom")
        return [await command() for command in self.queued]


def make_layer(redis):
    return CacheLayer(redis, encoder=None)  # index=None -> semantic tier is skipped


def counting_compute():
    state = {"calls": 0, "vec": "unset"}

    async def compute(vec):
        state["calls"] += 1
        state["vec"] = vec
        await asyncio.sleep(0.3)  # the "slow database / FAISS search"
        return RESULT

    return compute, state


def reset_config():
    mod.LOCK_WAIT_MAX_S = 5.0
    mod.CB_COOLDOWN_S = 5.0


async def test_single_flight():
    redis = FakeRedis()
    layer = make_layer(redis)
    compute, st = counting_compute()

    out = await asyncio.gather(
        *[layer.get_or_compute("how to reverse a list", 5, "hybrid", compute) for _ in range(200)]
    )

    kinds = [k for _, k in out]
    assert st["calls"] == 1, f"expected 1 compute, got {st['calls']}"
    assert kinds.count(None) == 1, kinds.count(None)
    assert kinds.count("coalesced") == 199, kinds.count("coalesced")
    assert all(r == RESULT for r, _ in out)
    assert not any(k.startswith("lock:") for k in redis.data), "lock was not released"
    print(f"ok  single-flight: 200 concurrent requests -> {st['calls']} compute")


async def test_warm_hit_skips_lock():
    redis = FakeRedis()
    layer = make_layer(redis)
    compute, _ = counting_compute()
    await layer.get_or_compute("q", 5, "hybrid", compute)

    async def boom(_vec):
        raise AssertionError("compute must not run on a hit")

    res, kind = await layer.get_or_compute("q", 5, "hybrid", boom)
    assert kind == "exact", kind
    print("ok  warm hit returns from cache, no lock taken")


async def test_release_is_owner_only():
    redis = FakeRedis()
    layer = make_layer(redis)
    await layer._acquire_lock("lock:k", "owner-a")
    await layer._release_lock("lock:k", "someone-else")
    assert redis.store_get("lock:k") == "owner-a", "non-owner released the lock"
    await layer._release_lock("lock:k", "owner-a")
    assert redis.store_get("lock:k") is None
    print("ok  only the lock owner can release it")


async def test_breaker_opens_and_recovers():
    reset_config()
    redis = FakeRedis()
    redis.fail = True
    layer = make_layer(redis)
    computed = 0

    async def compute(_vec):
        nonlocal computed
        computed += 1
        return RESULT

    for _ in range(10):
        res, kind = await layer.get_or_compute("q", 5, "hybrid", compute)
        assert kind is None
    assert computed == 10, "every request must still be served while Redis is down"
    assert redis.calls == mod.CB_FAILURE_THRESHOLD, (
        f"breaker should stop Redis traffic after {mod.CB_FAILURE_THRESHOLD} "
        f"failures, saw {redis.calls} calls"
    )

    # Redis comes back; after the cooldown the breaker closes and caching resumes.
    mod.CB_COOLDOWN_S = 0.1
    layer._open_until = time.monotonic() + 0.1
    redis.fail = False
    await asyncio.sleep(0.15)
    res, kind = await layer.get_or_compute("q", 5, "hybrid", compute)
    assert kind is None and redis.store_get("search:hybrid:5:q") is not None
    res, kind = await layer.get_or_compute("q", 5, "hybrid", compute)
    assert kind == "exact"
    print("ok  Redis down -> served by compute; breaker stops Redis calls, then recovers")
    reset_config()


async def test_wait_timeout_fails_open():
    mod.LOCK_WAIT_MAX_S = 0.3  # shrink the wait so the test is quick
    redis = FakeRedis()
    layer = make_layer(redis)
    # A holder that never finishes and never caches.
    await layer._acquire_lock(layer.lock_key("q", 5, "hybrid"), "stuck-holder")
    compute, st = counting_compute()

    t0 = time.monotonic()
    res, kind = await layer.get_or_compute("q", 5, "hybrid", compute)
    assert st["calls"] == 1 and kind is None
    assert time.monotonic() - t0 < 1.5
    print("ok  stuck lock holder -> waiter gives up after the max wait and computes")
    reset_config()


async def test_clear_uses_scan_and_keeps_locks():
    redis = FakeRedis()
    layer = make_layer(redis)
    for i in range(1200):
        await redis.set(f"search:hybrid:5:q{i}", "[]")
    await redis.set("lock:search:hybrid:5:q1", "tok")
    cleared = await layer.clear()  # FakeRedis.keys() raises if KEYS is used
    assert cleared == 1200, cleared
    assert redis.store_get("lock:search:hybrid:5:q1") == "tok"
    assert not any(k.startswith("search:") for k in redis.data)
    print("ok  clear() uses SCAN/UNLINK in batches and leaves lock keys alone")


async def test_stats_memoised():
    redis = FakeRedis()
    layer = make_layer(redis)
    await redis.set("search:hybrid:5:a", "[]")
    s1 = await layer.stats()
    s2 = await layer.stats()
    assert s1 == s2 == {"exact_cached": 1, "semantic_cached": 0}
    assert redis.scans == 1, f"expected one SCAN, got {redis.scans}"
    print("ok  stats() memoises the key count between /health calls")


def test_backoff_has_jitter_and_cap():
    delays = [CacheLayer._backoff_delay(a) for a in range(12)]
    assert all(0 < d <= mod.LOCK_BACKOFF_CAP_S for d in delays)
    same_attempt = {round(CacheLayer._backoff_delay(6), 6) for _ in range(50)}
    assert len(same_attempt) > 1, "no jitter"
    print("ok  backoff is capped and jittered")


async def main():
    mod.REDIS_PIPELINE = False
    test_backoff_has_jitter_and_cap()
    await test_single_flight()
    await test_warm_hit_skips_lock()
    await test_release_is_owner_only()
    await test_breaker_opens_and_recovers()
    await test_wait_timeout_fails_open()
    await test_clear_uses_scan_and_keeps_locks()
    await test_stats_memoised()

    print("\nwith REDIS_PIPELINE on:")
    mod.REDIS_PIPELINE = True
    await test_single_flight()
    await test_warm_hit_skips_lock()
    await test_breaker_opens_and_recovers()
    await test_wait_timeout_fails_open()
    print("\nall checks passed")


if __name__ == "__main__":
    asyncio.run(main())
