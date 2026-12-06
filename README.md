# Stack Overflow Semantic Search Engine

A hybrid search engine over 40K Stack Overflow questions combining BM25S keyword retrieval and SBERT semantic embeddings, fused via Reciprocal Rank Fusion (RRF). Exposes a FastAPI server with three retrieval modes and a two-tier Redis cache.

---

## Features

- **Hybrid search** — BM25S keyword retrieval and SBERT semantic embeddings (384-dim) fused via RRF
- **Three retrieval modes** — `keyword`, `semantic`, `hybrid`
- **Two-tier Redis caching** — exact query matching with normalisation plus a RedisVL semantic cache for fuzzy hits on paraphrased queries
- **Offline index pipeline** — BM25S, SBERT embeddings, and FAISS indexes built once and persisted to disk, decoupled from server startup
- **Fully async** — FastAPI with async Redis and index access throughout, optimised for concurrent load
- **Dataset cleaning** — raw HTML stripped from question bodies, filtered by quality score for a clean 40K subset

---

## Architecture

```
Query
  ↓
Normalise (lowercase, strip punctuation)
  ↓
Redis exact cache                   (~1ms on hit)
  ↓ miss
Semantic cache (SBERT + RedisVL)    (~5ms on hit, same mode + top_k only)
  ↓ miss
Redis lock  (one request per key computes, the rest back off with jitter)
  ↓ winner
Full search  (worker threads, run concurrently)
  ├── BM25S  keyword search
  └── FAISS  semantic search
       ↓
      RRF fusion
       ↓
     Results                        (~50-100ms)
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

**1. Clone the repo**
```bash
git clone https://github.com/hib6498/so-semantic-search
cd so-semantic-search
```

**2. Install dependencies**
```bash
uv sync --locked
```

**4. Build indexes** (run once — takes 5-10 mins for embeddings)
```bash
python build_indexes.py
```

**5. Start Redis**
```bash
docker compose up -d
```

**6. Start the server**
First `cd` into app folder
```bash
uv run uvicorn app:app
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

### `DELETE /cache`
Flushes all exact and semantic cached queries.

---

## How It Works

**BM25S** indexes question text and retrieves results based on term frequency — fast and precise for exact keyword matches like function names, error messages, and language-specific syntax.

**SBERT** encodes each question into a 384-dimensional vector capturing semantic meaning. Queries are embedded at runtime and compared against the index using cosine similarity, handling synonyms, paraphrasing, and conceptual queries that keyword search misses entirely.

**RRF fusion** merges the two ranked lists without needing to normalise their scores. A document ranked highly by both methods rises to the top regardless of raw score magnitude.

**Two-tier cache** normalises incoming queries (lowercase, punctuation stripped) and checks Redis for an exact match first. On a miss, the query is embedded with SBERT and compared against a RedisVL vector index of previously cached query embeddings. Queries above the cosine similarity threshold return a cached result without touching FAISS or BM25S, bringing average latency from 200ms to 40ms on repeated queries.

---

## Concurrency & Caching Notes

- **Stampede guard** — on a cache miss, one request per key takes `SET lock:<key> <token> NX PX 10000` and runs the search; the others poll the exact cache with exponential backoff + jitter instead of hitting FAISS/BM25. The lock is released with a compare-and-delete Lua script. Redis errors or a wait timeout fall back to computing locally. Responses that waited report `cache_type: "coalesced"`.
- **Event loop stays free** — SBERT, FAISS and BM25 calls run via `asyncio.to_thread`; hybrid mode runs both retrievers concurrently. The query is embedded once per request and reused by the semantic cache and FAISS. Encoding is serialised by a lock because HF tokenizers are not thread-safe.
- **Semantic cache** — entries expire with `CACHE_TTL`, are keyed per (query, mode, top_k), and are only matched against entries with the same mode and top_k. The index is `semantic_cache_v2`; the legacy `semantic_cache` index and its documents are dropped on startup.
- **Redis resilience** — bounded connection pool, 0.5s socket timeout, and a per-worker circuit breaker (5 failures -> skip Redis for 5s). `/health` and `DELETE /cache` use `SCAN`/`UNLINK`, never `KEYS`; `/health` memoises the key count for 10s.
- **Process layout** — worker count comes from `WEB_CONCURRENCY` (default 2 in the Dockerfile). Torch/FAISS threads per worker default to `cpu_count // workers`; override with `TORCH_NUM_THREADS`. `--limit-concurrency 256` makes an overloaded worker return 503 instead of queueing forever.
- **Verify the lock** — `uv run python stampede_check.py` (no Redis needed).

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