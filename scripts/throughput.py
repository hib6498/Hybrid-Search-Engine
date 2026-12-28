"""Locust load tests for the hybrid search API.

Three scenarios, each a separate user class. Run ONE per test run, from the
repo root, ideally from a different machine than the server:

  Steady state (warmed cache, realistic skewed query mix) -> latency under load
      uv run locust -f scripts/throughput.py SteadyUser --host http://localhost:8000 \
          --headless -u 50 -r 10 -t 3m --csv steady

  Cold misses (cache cleared, every query unseen) -> cost of the miss path
      uv run locust -f scripts/throughput.py ColdMissUser --host http://localhost:8000 \
          --headless -u 20 -r 5 -t 2m --csv cold

  Stampede (all users hit the same brand-new key at the same instant, every
  ROUND_SECONDS) -> verifies the Redis lock: ~1 "computed" per round
      uv run locust -f scripts/throughput.py StampedeUser --host http://localhost:8000 \
          --headless -u 200 -r 200 -t 1m --csv stampede

Stats rows are split by how the server answered, e.g. "/search [exact]",
"/search [semantic]", "/search [coalesced]", "/search [computed]", so p50/p95/p99
are reported per cache outcome instead of one blended number.

Environment knobs (all optional):
  USER_RPS=1          target requests/second per user (SteadyUser, ColdMissUser)
  ZIPF_S=1.1          skew of the steady-state mix (higher = hotter hot set)
  VARIANT_P=0.1       fraction of steady-state queries sent as light paraphrases
  WARMUP=200          hot queries to pre-load per mode before SteadyUser starts
  CLEAR_CACHE=1       DELETE /cache before every run (set 0 to keep the cache)
  ROUND_SECONDS=10    length of one stampede round
  SEED=42             makes the query mix reproducible
"""

import bisect
import csv
import itertools
import os
import random
import time
from collections import Counter, defaultdict

import gevent
import requests
from locust import HttpUser, constant, constant_throughput, events, task

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "app", "data", "so_cleaned.csv")

SEED = int(os.getenv("SEED", "42"))
USER_RPS = float(os.getenv("USER_RPS", "1"))
ZIPF_S = float(os.getenv("ZIPF_S", "1.1"))
VARIANT_P = float(os.getenv("VARIANT_P", "0.1"))
WARMUP = int(os.getenv("WARMUP", "200"))
CLEAR_CACHE = os.getenv("CLEAR_CACHE", "1") != "0"
ROUND_SECONDS = float(os.getenv("ROUND_SECONDS", "10"))
TOP_K = 5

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


# --------------------------------------------------------------------------- #
# Query pools: built from real dataset titles, split so scenarios don't overlap
# --------------------------------------------------------------------------- #


def load_titles() -> list[str]:
    titles: list[str] = []
    try:
        with open(DATA_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = (row.get("Title") or "").strip()
                if t:
                    titles.append(t)
    except OSError as e:
        print(f"[throughput] could not read {DATA_PATH} ({e}); using fallback queries")
    titles = list(dict.fromkeys(titles))  # de-dupe, keep order
    if len(titles) < 100:
        titles = FALLBACK_QUERIES[:]
    random.Random(SEED).shuffle(titles)
    return titles


TITLES = load_titles()
_n = len(TITLES)
ZIPF_POOL = TITLES[: max(1, _n // 4)]  # steady-state mix (+ warmup)
# The whole title list gives a cold-only run the most distinct queries; the
# default slice keeps this pool apart from the steady-state and stampede pools.
COLD_POOL = TITLES if os.getenv("COLD_POOL_ALL") == "1" else TITLES[_n // 4 : max(_n // 4 + 1, 3 * _n // 4)]
STAMPEDE_POOL = TITLES[3 * _n // 4 :] or TITLES  # one key per round

# Zipf weights: rank 1 is the hottest. Cumulative form for fast weighted picks.
_weights = [1.0 / (rank + 1) ** ZIPF_S for rank in range(len(ZIPF_POOL))]
ZIPF_CUM = list(itertools.accumulate(_weights))

_VARIANTS = [
    lambda t: t.lower(),  # normalised away -> exact-cache hit
    lambda t: t + " ?",  # normalised away -> exact-cache hit
    lambda t: f"how to {t.lower()}",  # likely a semantic-cache candidate
    lambda t: f"{t} help",  # likely a semantic-cache candidate
]

MODES = ["hybrid", "semantic", "keyword"]
MODE_WEIGHTS = [60, 20, 20]


def zipf_query(rng: random.Random) -> str:
    idx = bisect.bisect_left(ZIPF_CUM, rng.random() * ZIPF_CUM[-1])
    query = ZIPF_POOL[min(idx, len(ZIPF_POOL) - 1)]
    if rng.random() < VARIANT_P:
        query = rng.choice(_VARIANTS)(query)
    return query


_cold_iter = itertools.cycle(COLD_POOL)  # gevent is cooperative: next() is safe


# --------------------------------------------------------------------------- #
# Bookkeeping (printed when the run ends)
# --------------------------------------------------------------------------- #

COUNTS: Counter = Counter()  # cache outcome -> count
ROUNDS: dict[int, Counter] = defaultdict(Counter)  # stampede round -> outcomes

_user_ids = itertools.count()

class SearchMixin:
    def _start_user(self):
        # A per-user counter (not id(self), which differs between runs) keeps
        # the query and mode sequence reproducible for a given SEED.
        self.rng = random.Random(f"{SEED}-{next(_user_ids)}")
        # Users start together and run at a fixed rate, so without an offset
        # their requests arrive in lockstep bursts. A random initial delay
        # spreads the arrivals evenly across each period.
        gevent.sleep(self.rng.random() / USER_RPS)

    def _search(self, query: str, mode: str = "hybrid", top_k: int = TOP_K):
        with self.client.post(
            "/search",
            json={"query": query, "top_k": top_k, "mode": mode},
            name="/search",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return None
            try:
                body = resp.json()
            except ValueError:
                resp.failure("response was not JSON")
                return None
            if not body.get("results"):
                resp.failure("empty results")
                return None

            outcome = body.get("cache_type") or "computed"
            # Re-label the stats row so latency is split by cache outcome.
            meta = getattr(resp, "request_meta", None)
            if meta is not None:
                meta["name"] = f"/search [{outcome}]"
            COUNTS[outcome] += 1
            resp.success()
            return outcome


# --------------------------------------------------------------------------- #
# Scenario 1: steady state
# --------------------------------------------------------------------------- #


class SteadyUser(SearchMixin, HttpUser):
    """Warmed cache + skewed popularity: a hot head, a long tail of misses."""

    wait_time = constant_throughput(USER_RPS)

    def on_start(self):
        self._start_user()

    @task(49)
    def search(self):
        mode = self.rng.choices(MODES, MODE_WEIGHTS)[0]
        self._search(zipf_query(self.rng), mode)

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")


# --------------------------------------------------------------------------- #
# Scenario 2: cold misses
# --------------------------------------------------------------------------- #


class ColdMissUser(SearchMixin, HttpUser):
    """Every request is a query the cache has never seen -> pure miss-path cost."""

    wait_time = constant_throughput(USER_RPS)

    def on_start(self):
        self._start_user()

    @task
    def cold(self):
        mode = self.rng.choices(MODES, MODE_WEIGHTS)[0]
        self._search(next(_cold_iter), mode)


# --------------------------------------------------------------------------- #
# Scenario 3: stampede
# --------------------------------------------------------------------------- #


class StampedeUser(SearchMixin, HttpUser):
    """All users request the same never-cached key at the start of each round.

    The round (and therefore the key) comes from the wall clock, so every user
    agrees on it without coordinating. With the lock working, each round should
    show ~1 "computed" and the rest "coalesced".
    """

    wait_time = constant(0)

    @task
    def burst(self):
        now = time.time()
        next_boundary = (int(now // ROUND_SECONDS) + 1) * ROUND_SECONDS
        gevent.sleep(next_boundary - now)

        round_id = int(next_boundary // ROUND_SECONDS)
        query = STAMPEDE_POOL[round_id % len(STAMPEDE_POOL)]
        outcome = self._search(query, "hybrid")
        if outcome:
            ROUNDS[round_id][outcome] += 1


# --------------------------------------------------------------------------- #
# Setup / teardown hooks
# --------------------------------------------------------------------------- #


@events.test_start.add_listener
def prepare(environment, **_):
    host = (environment.host or "").rstrip("/")
    if not host:
        return
    names = {c.__name__ for c in environment.user_classes}
    session = requests.Session()

    if CLEAR_CACHE:
        try:
            r = session.delete(f"{host}/cache", timeout=30)
            print(f"[throughput] cache cleared: {r.status_code} {r.text[:80]}")
        except requests.RequestException as e:
            print(f"[throughput] could not clear cache: {e}")

    if "SteadyUser" in names and WARMUP > 0:
        hot = ZIPF_POOL[:WARMUP]
        print(f"[throughput] warming {len(hot)} hot queries x {len(MODES)} modes ...")
        for i, query in enumerate(hot, 1):
            for mode in MODES:
                try:
                    session.post(
                        f"{host}/search",
                        json={"query": query, "top_k": TOP_K, "mode": mode},
                        timeout=60,
                    )
                except requests.RequestException:
                    pass
            if i % 50 == 0:
                print(f"[throughput]   warmed {i}/{len(hot)}")
        print("[throughput] warmup done")


@events.quitting.add_listener
def summary(environment, **_):
    total = sum(COUNTS.values())
    if not total:
        return
    print("\n[throughput] responses by cache outcome")
    for outcome, n in COUNTS.most_common():
        print(f"  {outcome:<10} {n:>7}  ({n / total:.1%})")

    if ROUNDS:
        computed = [r.get("computed", 0) for r in ROUNDS.values()]
        coalesced = [r.get("coalesced", 0) for r in ROUNDS.values()]
        print(f"\n[throughput] stampede rounds: {len(ROUNDS)}")
        print(
            f"  computed per round : min {min(computed)}  "
            f"avg {sum(computed) / len(computed):.2f}  max {max(computed)}  (ideal: 1)"
        )
        print(
            f"  coalesced per round: min {min(coalesced)}  "
            f"avg {sum(coalesced) / len(coalesced):.1f}  max {max(coalesced)}"
        )
        if max(computed) > 1:
            print(
                "  NOTE: >1 computed in a round means requests slipped past the lock "
                "(wait timeout, lock TTL expiry, or the first round overlapping startup)."
            )