"""Closed-loop Locust scenarios: a fixed number of connections, each always busy.

A database sits behind a small connection pool whose connections never idle: a
client sends its next request the moment the previous answer arrives. Each
Locust user here is one such connection, so concurrency is exactly the user
count and throughput is whatever the server sustains at that concurrency.
Drive it through scripts/sweep.py to find the concurrency where adding
connections stops adding throughput.

Scenarios (SCENARIO):
  cold   every request is a query the cache has never seen; measures the
         capacity of the miss path
  mixed  skewed popularity against a pre-warmed cache, with a share of light
         paraphrases; measures the capacity of a cache-heavy workload

Environment knobs (all optional):
  SCENARIO=cold      cold | mixed
  MODE=mixed         mixed (60/20/20 hybrid/semantic/keyword), or one of
                     hybrid | semantic | keyword to isolate a single mode
  HOT_SIZE=2000      distinct popular queries in the mixed scenario
  WARMUP=300         hottest queries pre-loaded per mode before a mixed run
  ZIPF_S=1.1         skew of the mixed scenario (higher = hotter hot set)
  VARIANT_P=0.1      share of mixed queries sent as light paraphrases
  SEED=42            makes the query order reproducible

Stats rows are split by how the server answered ("/search [exact]",
"/search [semantic]", "/search [coalesced]", "/search [computed]").
"""

import bisect
import csv
import itertools
import os
import random
from collections import Counter

import requests
from gevent.pool import Pool
from locust import FastHttpUser, constant, events, task

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "app", "data", "so_cleaned.csv")

SCENARIO = os.getenv("SCENARIO", "cold")
MODE = os.getenv("MODE", "mixed")
SEED = int(os.getenv("SEED", "42"))
HOT_SIZE = int(os.getenv("HOT_SIZE", "2000"))
WARMUP = int(os.getenv("WARMUP", "300"))
ZIPF_S = float(os.getenv("ZIPF_S", "1.1"))
VARIANT_P = float(os.getenv("VARIANT_P", "0.1"))
TOP_K = 5

MODES = ["hybrid", "semantic", "keyword"]
MODE_WEIGHTS = [60, 20, 20]

if SCENARIO not in ("cold", "mixed"):
    raise SystemExit(f"SCENARIO must be cold or mixed, got {SCENARIO!r}")
if MODE not in ("mixed", *MODES):
    raise SystemExit(f"MODE must be mixed or one of {MODES}, got {MODE!r}")

FALLBACK_QUERIES = [
    "how to reverse a list in python",
    "null pointer exception java",
    "javascript async await not working",
    "sort dictionary by value",
    "connect to database using python",
    "what is a closure in javascript",
    "how to read a file in python",
    "difference between list and tuple",
    "how to merge two dictionaries",
    "fix index out of bounds error",
    "python list comprehension example",
    "how to use regex in python",
    "sql left join vs inner join",
    "remove duplicates from list python",
    "how to handle exceptions in java",
]


def load_titles() -> list[str]:
    titles: list[str] = []
    try:
        with open(DATA_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                title = (row.get("Title") or "").strip()
                if title:
                    titles.append(title)
    except OSError as e:
        print(f"[closed_loop] could not read {DATA_PATH} ({e}); using fallback queries")
    titles = list(dict.fromkeys(titles))  # de-dupe, keep order
    if len(titles) < 100:
        titles = FALLBACK_QUERIES[:]
    random.Random(SEED).shuffle(titles)
    return titles


TITLES = load_titles()
HOT_POOL = TITLES[: max(1, min(HOT_SIZE, len(TITLES)))]

_zipf_cum = list(
    itertools.accumulate(1.0 / (rank + 1) ** ZIPF_S for rank in range(len(HOT_POOL)))
)

_VARIANTS = [
    lambda t: t.lower(),  # normalised away -> exact-cache hit
    lambda t: t + " ?",  # normalised away -> exact-cache hit
    lambda t: f"how to {t.lower()}",  # likely a semantic-cache candidate
    lambda t: f"{t} help",  # likely a semantic-cache candidate
]

_user_ids = itertools.count()  # gevent is cooperative: next() is safe
_cold_passes = 0
OUTCOMES: Counter = Counter()


def _cold_queries():
    """Walk the whole title list once, then start over (and count the restart)."""
    global _cold_passes
    while True:
        yield from TITLES
        _cold_passes += 1


_cold_iter = _cold_queries()


def zipf_query(rng: random.Random) -> str:
    idx = bisect.bisect_left(_zipf_cum, rng.random() * _zipf_cum[-1])
    query = HOT_POOL[min(idx, len(HOT_POOL) - 1)]
    if rng.random() < VARIANT_P:
        query = rng.choice(_VARIANTS)(query)
    return query


def pick_mode(rng: random.Random) -> str:
    if MODE != "mixed":
        return MODE
    return rng.choices(MODES, MODE_WEIGHTS)[0]


@events.test_start.add_listener
def warm_cache(environment, **_):
    """Load the hottest queries first so a mixed run measures a warmed cache.

    These requests bypass Locust's client, so they are not part of the stats.
    """
    if SCENARIO != "mixed":
        return
    modes = MODES if MODE == "mixed" else [MODE]
    jobs = [(q, m) for m in modes for q in HOT_POOL[:WARMUP]]

    def send(job):
        query, mode = job
        try:
            requests.post(
                f"{environment.host}/search",
                json={"query": query, "top_k": TOP_K, "mode": mode},
                timeout=60,
            )
        except requests.RequestException:
            pass  # a failed warm-up request only leaves that query cold

    Pool(16).map(send, jobs)
    print(f"[closed_loop] warmed {len(jobs)} requests")


# Registered after warm_cache, so it runs once warming has finished.
@events.test_start.add_listener
def reset_server_timings(environment, **_):
    try:
        requests.delete(f"{environment.host}/stats", timeout=10).raise_for_status()
    except requests.RequestException as e:
        print(f"[closed_loop] could not reset server timings: {e}")


@events.test_stop.add_listener
def report(environment, **_):
    print(f"[closed_loop] outcomes: {dict(OUTCOMES)}")
    if _cold_passes:
        print(
            f"[closed_loop] WARNING: the title list was exhausted {_cold_passes} time(s); "
            "later requests repeat earlier queries, so the run was not fully cold"
        )


class ClosedLoopUser(FastHttpUser):
    """One always-busy connection."""

    wait_time = constant(0)

    def on_start(self):
        self.rng = random.Random(f"{SEED}-{next(_user_ids)}")

    @task
    def search(self):
        query = next(_cold_iter) if SCENARIO == "cold" else zipf_query(self.rng)
        with self.client.post(
            "/search",
            json={"query": query, "top_k": TOP_K, "mode": pick_mode(self.rng)},
            name="/search",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                body = resp.json()
            except ValueError:
                resp.failure("response was not JSON")
                return
            if not body.get("results"):
                resp.failure("empty results")
                return
            outcome = body.get("cache_type") or "computed"
            # Re-label the stats row so latency is split by cache outcome.
            resp.request_meta["name"] = f"/search [{outcome}]"
            OUTCOMES[outcome] += 1
            resp.success()
