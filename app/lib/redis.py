from redis import Redis, RedisError
import json
import logging
from config.config import CACHE_TTL

log = logging.getLogger(__name__)


def cache_key(query: str, top_k: int, mode: str) -> str:
    return f"search:{mode}:{top_k}:{query.strip().lower()}"


def get_cached(cache: Redis, key: str):
    if cache is None:
        return None
    try:
        value = cache.get(key)
        if value:
            log.info(f"Cache hit — {key}")
            return json.loads(value)
    except RedisError as e:
        log.warning(f"Redis read error — {e}")
    return None


def set_cached(cache: Redis, key: str, value: list):
    if cache is None:
        return
    try:
        cache.setex(key, CACHE_TTL, json.dumps(value))
        log.info(f"Cache set — {key} (TTL {CACHE_TTL}s)")
    except RedisError as e:
        log.warning(f"Redis write error — {e}")
