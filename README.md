# Stack Overflow Semantic Search Engine

A hybrid search engine over 45K Stack Overflow questions combining BM25S keyword retrieval and SBERT semantic embeddings, fused via Reciprocal Rank Fusion (RRF). Exposes a FastAPI server with three retrieval modes and a two-tier Redis cache.

---

## Features

- **Hybrid search** — BM25S keyword retrieval and SBERT semantic embeddings (384-dim) fused via RRF
- **Three retrieval modes** — `keyword`, `semantic`, `hybrid`
- **Two-tier Redis caching** — exact query matching with normalisation plus a RedisVL semantic cache for fuzzy hits on paraphrased queries
- **Offline index pipeline** — BM25S, SBERT embeddings, and FAISS indexes built once and persisted to disk, decoupled from server startup
- **Non-blocking** — FastAPI with async Redis; FAISS and BM25S searches run in worker threads and query embedding runs on a dedicated micro-batched encoder thread (GPU optional), so the event loop stays free
- **Stampede protection** — a Redis lock lets one request per key compute on a cache miss while the rest back off with jitter
- **Dataset cleaning** — raw HTML stripped from question bodies, filtered by quality score for a clean 45K subset

---

## Architecture

```
Query
  ↓
Normalise (lowercase, strip punctuation)
  ↓
Redis exact cache
  ↓ miss
Semantic cache (SBERT + RedisVL)    (same mode + top_k only)
  ↓ miss
Redis lock  (one request per key computes, the rest back off with jitter)
  ↓ winner
Full search  (worker threads, run concurrently)
  ├── BM25S  keyword search
  └── FAISS  semantic search
       ↓
      RRF fusion
       ↓
     Results
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Semantic embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Keyword search | `bm25s` |
| Vector index | `faiss-cpu` |
| API server | `FastAPI` |
| Caching | `Redis` + `redisvl` via Docker Compose |
| Data | Stack Overflow dataset (Kaggle) |

---

## Setup

Every command below is run from the repo root and goes through [`uv`](https://docs.astral.sh/uv/).

**1. Clone the repo**
```bash
git clone https://github.com/hib6498/Hybrid-Search-Engine
cd Hybrid-Search-Engine
```

**2. Install dependencies**
```bash
uv sync --locked
```

**3. Build indexes** (run once — takes 5-10 mins for embeddings)
```bash
uv run scripts/build_indexes.py
```

**4. Start Redis**
```bash
docker compose up -d redis
```

**5. Start the server**
```bash
REDIS_HOST=localhost uv run --directory app uvicorn app:app --host 0.0.0.0 --port 8000 --no-access-log
```
`REDIS_HOST` defaults to `redis` (the Docker Compose service name), so it must be set to `localhost` when the server runs outside Docker. Other settings (device, batching, cache switches) are read from a git-ignored `.env`; copy `env.example` to start. Set `WEB_CONCURRENCY=4` to run multiple workers (see *Process layout* below).

**Or run everything in Docker** (build the indexes first; they are copied into the image)
```bash
docker compose up --build
```
The container encodes on the CPU. To use an NVIDIA GPU, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and add the GPU override:
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

---

## Project Structure

```
app/
  app.py             FastAPI routes
  app_state.py       index / model / Redis loading and shutdown
  config/config.py   paths, cache TTL, lock + circuit-breaker settings
  lib/redis.py       two-tier cache, stampede lock, circuit breaker
  lib/search_index.py  FAISS and BM25S search, batched SBERT encoding
  lib/faiss_index.py  index types: build and search settings
  lib/encoder.py      query encoder on PyTorch or ONNX Runtime
  lib/batch_encoder.py  micro-batched query embeddings + query-vector cache
  lib/micro_batcher.py  generic async micro-batcher
  lib/stage_timer.py    per-stage timings and the request-timing middleware
  lib/redis_timing.py   Redis pool wait and per-command timings
  lib/rrf_fusion.py  reciprocal rank fusion
  models/            request / response schemas
  data/              dataset
  output/            built indexes (git-ignored)
env.example          template for the git-ignored .env
scripts/
  build_indexes.py   one-off index build
  stampede_check.py  lock / breaker checks (no Redis needed)
  throughput.py      Locust load tests (steady, cold-miss, stampede)
  closed_loop.py     fixed-concurrency Locust scenarios
  sweep.py           concurrency sweep: throughput and latency per level
  ab_runs.py         alternate two server configurations over repeats
  compare_configs.py sweep several server configurations side by side
  bench_inference.py encoder / search micro-benchmarks
  bench_batcher.py   micro-batcher benchmark
  bench_index.py     recall and speed of each FAISS index type
  bench_encoder.py   PyTorch vs ONNX encoder speed and agreement
```

---

## API Reference

### `POST /search`

```json
{
  "query": "how to reverse a list in python",
  "top_k": 5,
  "mode": "hybrid"
}
```

**mode options:** `hybrid` · `semantic` · `keyword`

**Response:**
```json
{
  "query": "how to reverse a list in python",
  "mode": "hybrid",
  "cached": false,
  "cache_type": null,
  "results": [
    {
      "title": "How do I reverse a list in Python?",
      "tags": "python list",
      "score": 0.030612,
      "method": "hybrid"
    }
  ]
}
```

### `GET /health`
Returns server status, question count, vector count, and cache status (exact + semantic entry counts).

`/health` also reports per-stage timings under `stages`, for the worker process named by `pid`:

| Prefix | What it times |
|---|---|
| `http.*` | the whole request (also split by outcome), the work before the handler, response serialization |
| `cache.*` | each step of the cache lookup, lock and write path |
| `encoder.*` | batch queue wait, model inference, hand-back to the caller |
| `redis.*` | waiting for a pooled connection, then each command |
| `search.*` | FAISS, BM25, rank fusion, thread pool queueing |

Stages nest (`cache.compute` contains `search.*`), so they do not all add up.

### `DELETE /stats`
Zeroes the timings and encoder counters of the worker that serves the request.

### `DELETE /cache`
Flushes all exact and semantic cached queries.

---

## How It Works

**BM25S** indexes question text and retrieves results based on term frequency — fast and precise for exact keyword matches like function names, error messages, and language-specific syntax.

**SBERT** encodes each question into a 384-dimensional vector capturing semantic meaning. Queries are embedded at runtime and compared against the index using cosine similarity, handling synonyms, paraphrasing, and conceptual queries that keyword search misses entirely.

**RRF fusion** merges the two ranked lists without needing to normalise their scores. A document ranked highly by both methods rises to the top regardless of raw score magnitude.

**Two-tier cache** normalises incoming queries (lowercase, punctuation stripped) and checks Redis for an exact match first. On a miss, the query is embedded with SBERT and compared against a RedisVL vector index of previously cached query embeddings. Queries above the cosine similarity threshold return a cached result without touching FAISS or BM25S. Keyword-mode requests skip the semantic tier by default (`KEYWORD_SEMANTIC_CACHE=false`), so they do not embed the query at all.

---

## Concurrency & Caching Notes

- **Stampede guard** — on a cache miss, one request per key takes `SET lock:<key> <token> NX PX 10000` and runs the search; the others poll the exact cache with exponential backoff + jitter instead of hitting FAISS/BM25. The lock is released with a compare-and-delete Lua script. Redis errors or a wait timeout fall back to computing locally. Responses that waited report `cache_type: "coalesced"`.
- **Event loop stays free** — FAISS and BM25 calls run on a dedicated thread pool; hybrid mode runs both retrievers concurrently. Query embedding goes through a micro-batcher: concurrent requests are grouped into one model call on a single dedicated thread, so a burst is encoded together and the model is never used from two threads at once (HF tokenizers are not thread-safe). The query is embedded once per request and reused by the semantic cache and FAISS.
- **Semantic cache** — entries expire with `CACHE_TTL`, are keyed per (query, mode, top_k), and are only matched against entries with the same mode and top_k. The index is `semantic_cache_v2`; the legacy `semantic_cache` index and its documents are dropped on startup.
- **Redis resilience** — bounded connection pool, 0.5s socket timeout, and a per-worker circuit breaker (5 failures -> skip Redis for 5s). `/health` and `DELETE /cache` use `SCAN`/`UNLINK`, never `KEYS`; `/health` memoises the key count for 10s.
- **Process layout** — worker count comes from `WEB_CONCURRENCY` (default 4 in the Dockerfile). Torch threads per worker default to `cpu_count // workers` (override with `TORCH_NUM_THREADS`), and each FAISS search uses 1 thread (`FAISS_NUM_THREADS`). `--limit-concurrency 256` makes an overloaded worker return 503 instead of queueing forever.
- **Search threads** — `SEARCH_THREADS` sizes the pool that runs FAISS and BM25; `FAISS_NUM_THREADS` sets the OpenMP threads each FAISS search may use. `scripts/compare_configs.py` measures these against worker and Torch thread counts.
- **Redis round trips** — `REDIS_PIPELINE=true` sends the lock with the cache re-read, and the result write with the lock release, as one round trip each. The `redis.<COMMAND>` timings do not include pipelined commands.
- **Semantic cache index** — `SEMANTIC_INDEX_ALGO=hnsw` keeps lookups from slowing as the cache fills, at the risk of missing some hits.
- `scripts/compare_configs.py --group request` measures both.
- **Verify it** — see [Scripts](#scripts) for the lock checks and load tests.

---

## Performance

Measured on one laptop (RTX 4050 Laptop GPU with 6 GB, 12 logical cores, 15 GB RAM) with 45,000 questions, `all-MiniLM-L6-v2`, GPU fp16 inference and Redis in Docker. The load generator ran on the same machine as the server, so compare rows within a table rather than across machines. Each result says how it was measured.

### Throughput at fixed concurrency

Each connection sends its next request as soon as the previous answer arrives (`sweep.py`, 45 seconds per level, a fresh server per run, 0 failures). "Cold" sends only unseen queries. "Mixed" is a skewed mix on a warmed cache, where about 9 in 10 requests are cache hits.

Current defaults with 4 workers (`WEB_CONCURRENCY=4`, `TORCH_NUM_THREADS=1`), median of 4 runs:

| Connections | Cold req/s | Cold p99 | Mixed req/s | Mixed p99 |
|---|---|---|---|---|
| 8 | 249 | 70 ms | 2,205 | 46 ms |
| 32 | 463 | 120 ms | 3,720 | 73 ms |
| 64 | 507 | 250 ms | 4,560 | 100 ms |

The starting point, 1 worker with FAISS choosing its own thread count, median of 2 runs from an earlier session:

| Connections | Cold req/s | Cold p99 | Mixed req/s | Mixed p99 |
|---|---|---|---|---|
| 8 | 79 | 140 ms | 749 | 140 ms |
| 32 | 125 | 400 ms | 1,176 | 365 ms |
| 64 | 169 | 645 ms | 1,117 | 605 ms |

Most of the difference comes from two settings. With 1 worker, limiting each FAISS search to 1 OpenMP thread (now the default) raised cold throughput by 54 to 79% and mixed by 67 to 96%, because searches running side by side no longer oversubscribe the cores. Adding workers gave most of the rest.

### Faster in isolation, not under load

These are available as settings but off by default. Load figures are cold queries with 4 workers.

| Option | On its own | Under load |
|---|---|---|
| `FAISS_INDEX=hnsw` | about 14x faster per search, recall@5 0.998 | 357 vs 460 req/s at 32 connections, 477 vs 507 at 64 |
| `ENCODER_BACKEND=onnx` (O4) | 37 to 45% less time per batch of 4 to 8, recall@5 0.999 | 313 vs 461 req/s at 32 connections, 353 vs 504 at 64 |
| `SEMANTIC_INDEX_ALGO=hnsw` | not measured | 6 to 16% fewer req/s |
| `REDIS_PIPELINE=true` | two fewer round trips per miss | 2 to 4% more req/s; no clear effect on mixed |

The cause of the HNSW and ONNX slowdowns under load is not known. `FAISS_INDEX=ivf` needed `nprobe=64` to reach 0.98 recall@5 and was not load-tested at that setting.

The tables below are earlier measurements, taken with one uvicorn worker.

### Encoder and search, in isolation

From `scripts/bench_inference.py`, with no server involved:

| | CPU (4 threads) | GPU fp16 |
|---|---|---|
| One query | 4.1 ms | 2.6 ms |
| Batch of 32 | 463 queries/s | 3,695 queries/s |
| Batch of 64 | 596 queries/s | 4,823 queries/s |

A FAISS flat search takes about 3.4 ms per query, BM25S about 0.7 ms and building the result rows about 0.1 ms, so a cache miss needs roughly 8 ms of compute on its own. The latency measured under load below also includes batching, thread hand-offs and Redis round trips.

### Cache misses under load

20 users, every request a query the cache has never seen, 100 seconds per run, a fresh server per run, configurations alternated, 3 runs each. Every run had 1,970 requests and 0 failures. Requests arrived in synchronized bursts (the encoder's average batch was 7.5 to 9.5 at 20 requests/s), which is harsher than 20 steady requests per second.

| Keyword mode | Mean latency | Median | p95 | p99 | Queries embedded |
|---|---|---|---|---|---|
| Uses the semantic cache | 96.0 to 98.9 ms | 100 to 110 ms | 130 to 140 ms | 150 to 190 ms | 1,970 |
| Skips it (default) | 87.5 to 89.5 ms | 97 to 100 ms | 140 ms | 150 to 180 ms | 1,593 |

Ranges are the minimum and maximum of the three runs. Keyword results come from term matching, so they do not need the query vector; skipping the semantic tier for keyword mode cut embedding work by 19% and mean latency by about 9% (median of the three runs: 98.4 to 89.5 ms). Median and tail latency did not change.

### Steady load on a warmed cache

20 users at about 18 requests/s for 120 seconds, a skewed query mix with some paraphrases, one run, 2,131 search requests and 0 failures:

| Answered by | Requests | Median | p95 | p99 |
|---|---|---|---|---|
| Exact cache | 1,459 (68.5%) | 12 ms | 20 ms | 25 ms |
| Semantic cache | 117 (5.5%) | 28 ms | 53 ms | 58 ms |
| Computed | 555 (26.0%) | 53 ms | 77 ms | 88 ms |

The in-process query-vector cache answered 37% of embedding lookups in this run (472 of 1,277): the same text arrives again in another mode or `top_k`, so the model is skipped.

### What did not help

These were tried and are not in the code. Except where noted they are single runs, so read them as a direction, not a precise figure.

- **Batched FAISS search.** About 5x cheaper per query in isolation (3.4 ms to about 0.7 ms in batches of four or more), but it made the app's p95 worse: 230 to 540 ms on GPU and 200 to 640 ms on CPU in the cold-miss test.
- **Searching inline on the event loop** instead of in worker threads. Median latency roughly doubled (150 to 300 ms), because the work of a burst ran one request after another and held up Redis replies.
- **Python's thread switch interval.** The differences were 5 to 16% between single runs, within the roughly 18% spread seen between identical configurations before runs were repeated, so no effect is claimed.
- **The GPU at light load.** With 20 users the GPU run was not faster than the CPU run (median 180 vs 150 ms, single runs). The GPU's advantage is batched encoding throughput, shown in the first table.

### Limits of these numbers

One machine, with the client on the same host, so the load generator competes with the server for the CPU. Mixed throughput was still rising at 64 connections. The cold-miss table was measured under bursty arrivals; the Locust scripts now stagger users by default, so a re-run will not be directly comparable.

### Reproduce

```bash
uv run python scripts/bench_inference.py --label torch-gpu-fp16 --device cuda --fp16
uv run python scripts/ab_runs.py --a KEYWORD_SEMANTIC_CACHE=true --b KEYWORD_SEMANTIC_CACHE=false --repeats 3
uv run locust -f scripts/throughput.py SteadyUser --host http://localhost:8000 --headless -u 20 -r 5 -t 120s
uv run python scripts/sweep.py --scenario cold --concurrency 1 2 4 8 16 32 64
uv run python scripts/compare_configs.py --group request --scenario cold --repeats 4
uv run python scripts/compare_configs.py --group request --scenario mixed --repeats 4
```

In the last two, the `request-base` rows are the current defaults with 4 workers.

---

## Scripts

All scripts live in `scripts/` and are run **from the repo root** with `uv run`.

### `build_indexes.py`
Builds the BM25S index, SBERT embeddings and FAISS index into `app/output/`. Run once, before the first server start.
```bash
uv run scripts/build_indexes.py
```

### `stampede_check.py`
Checks the cache layer against an in-memory fake Redis — no Redis, GPU or dataset needed. It covers the single-flight lock (200 concurrent requests -> 1 compute), jittered backoff, owner-only lock release, fail-open on Redis errors or lock timeout, the circuit breaker, `SCAN`-based `clear()` and memoised stats.
```bash
uv run scripts/stampede_check.py
```

### `sweep.py` and `closed_loop.py`
Fixed-concurrency throughput test. Each Locust user is one always-busy connection (it sends its next request as soon as the previous answer arrives), and `sweep.py` repeats the test at several connection counts, each against a fresh server, to show where adding connections stops adding throughput. Redis must be running; the script starts and stops the server itself.
```bash
uv run python scripts/sweep.py --scenario cold --concurrency 1 2 4 8 16 32 64 --duration 45
uv run python scripts/sweep.py --scenario mixed
```
`--scenario cold` sends only unseen queries (miss path); `mixed` uses a skewed mix on a warmed cache. Pass `--env KEY=VALUE ...` to set server settings for a sweep. Results are written to `sweep_results/`.

### `ab_runs.py`
Compares two server configurations by alternating them over several repeats (fresh server each run) and printing the median of each. For example:
```bash
uv run python scripts/ab_runs.py --a KEYWORD_SEMANTIC_CACHE=true --b KEYWORD_SEMANTIC_CACHE=false --repeats 3
```

### `bench_inference.py` and `bench_batcher.py`
Encoder and search micro-benchmarks that need no running server; results are saved to `bench_results/`.

### `bench_index.py`
Compares the `flat`, `flat_ip`, `hnsw` and `ivf` indexes on recall@5 against exact search, latency and concurrent throughput. Pick one with `FAISS_INDEX`, tune it with `FAISS_EF_SEARCH` or `FAISS_NPROBE`, and clear the cache after switching, because cached results came from the previous index.
```bash
uv run python scripts/bench_index.py
uv run python scripts/compare_configs.py --group index
```

### `bench_encoder.py`
Compares the PyTorch encoder, as configured in `.env`, with ONNX Runtime: time per batch, recall@5 against PyTorch, and how often a semantic-cache decision changes. ONNX Runtime is an optional dependency. Select it with `ENCODER_BACKEND=onnx` (`USE_FP16` does not apply; the O4 file is already fp16), and clear the cache after switching.
```bash
uv sync --locked --extra onnx
uv run --extra onnx python scripts/bench_encoder.py
uv run --extra onnx python scripts/compare_configs.py --group encoder
```

### `throughput.py`
Locust load tests with three scenarios. Pick one by passing its class name, and run **one scenario per run**. The server must already be running.

| Scenario | What it measures |
|---|---|
| `SteadyUser` | Warmed cache and a Zipf-skewed mix of real dataset titles (a hot head plus a long tail of misses, about 10% light paraphrases). Latency under realistic load. |
| `ColdMissUser` | Cache cleared first, every query unseen. The cost of the miss path (SBERT + FAISS + BM25S). |
| `StampedeUser` | Every `ROUND_SECONDS`, all users request the same brand-new key at the same instant. Verifies the lock: about 1 `computed` per round, the rest `coalesced`. |

Headless runs (with CSV output):
```bash
# steady state
uv run locust -f scripts/throughput.py SteadyUser --host http://localhost:8000 --headless -u 50 -r 10 -t 3m --csv steady

# cold misses
uv run locust -f scripts/throughput.py ColdMissUser --host http://localhost:8000 --headless -u 20 -r 5 -t 2m --csv cold

# stampede (spawn all users at once)
uv run locust -f scripts/throughput.py StampedeUser --host http://localhost:8000 --headless -u 200 -r 200 -t 1m --csv stampede
```

Or with the web UI (opens on http://localhost:8089):
```bash
uv run locust -f scripts/throughput.py SteadyUser --host http://localhost:8000
```

**Reading the results** — stats rows are split by cache outcome (`/search [exact]`, `[semantic]`, `[coalesced]`, `[computed]`), so p50/p95/p99 are reported per outcome rather than blended. When a run ends, the script prints the share of each outcome and, for `StampedeUser`, how many requests computed per round (ideal: 1). Non-200 responses, invalid JSON and empty results count as failures, so 503s from `--limit-concurrency` show up there.

**Options** (environment variables, set before `uv run`):

| Variable | Default | Meaning |
|---|---|---|
| `USER_RPS` | `1` | Target requests per second per user (`SteadyUser`, `ColdMissUser`) |
| `ZIPF_S` | `1.1` | Skew of the steady-state mix (higher = hotter hot set) |
| `VARIANT_P` | `0.1` | Fraction of steady-state queries sent as light paraphrases |
| `WARMUP` | `200` | Hot queries pre-loaded per mode before `SteadyUser` starts |
| `CLEAR_CACHE` | `1` | `DELETE /cache` before the run (`0` to keep the cache) |
| `ROUND_SECONDS` | `10` | Length of one stampede round |
| `SEED` | `42` | Makes the query mix reproducible |

Example: `USER_RPS=2 SEED=7 uv run locust -f scripts/throughput.py SteadyUser --host http://localhost:8000 --headless -u 50 -r 10 -t 3m`

**For comparable numbers**, run Locust from a different machine than the server, keep the same `SEED` and hardware before and after a change, and compare the `--csv` files.

---

## Example Queries

| Query | Expected top result |
|---|---|
| `how to reverse a list` | How do I reverse a list in Python? |
| `flip array order` | How do I reverse a list in Python? (semantic cache hit) |
| `NullPointerException java` | NullPointerException when accessing object |
| `my loop never stops` | How to break out of an infinite loop |
| `combine two tables sql` | SQL JOIN syntax explained |

---

## Future Work

- Distributed sharding across multiple FAISS nodes with coordinator fan-out
- etcd-based service discovery for shard registry
- Fine-tune SBERT on SO question-duplicate pairs for domain-specific embeddings