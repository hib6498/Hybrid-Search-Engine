# Stack Overflow Semantic Search Engine

A hybrid search engine over 31K Stack Overflow questions combining BM25S keyword retrieval and SBERT semantic embeddings, fused via Reciprocal Rank Fusion (RRF). Exposes a FastAPI server with three retrieval modes and a Redis cache layer.

---

## Features

- **Hybrid search** — combines BM25S keyword retrieval and SBERT semantic embeddings (384-dim) fused via RRF
- **Three retrieval modes** — `keyword`, `semantic`, `hybrid`
- **Two-tier Redis caching** — exact query matching with normalisation (lowercase, punctuation stripping) plus a semantic cache layer (RedisVL vector index) for fuzzy hits on paraphrased queries
- **Offline index pipeline** — BM25S, SBERT embeddings, and FAISS indexes built once and persisted to disk, decoupled from server startup
- **FastAPI** — RESTful API with auto-generated docs at `/docs`

---

## Architecture

```
Query
  ↓
Normalise (lowercase, strip punctuation)
  ↓
Redis exact cache              (~1ms on hit)
  ↓ miss
Semantic cache (SBERT + RedisVL)  (~5ms on hit)
  ↓ miss
Full search
  ├── BM25S  keyword search
  └── FAISS  semantic search
       ↓
      RRF fusion
       ↓
     Results                   (~50-100ms)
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

**3. Build indexes** (run once — takes 5-10 mins for embeddings)
```bash
python build_indexes.py
```

**4. Start Redis**
```bash
docker compose up -d
```

**5. Start the server**
```bash
uv run fastapi dev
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

**SBERT** encodes each question into a 384-dimensional vector capturing semantic meaning. Queries are embedded at runtime and compared against the index using cosine similarity — handles synonyms, paraphrasing, and conceptual queries that keyword search misses entirely.

**RRF fusion** merges the two ranked lists without needing to normalise their scores — a document ranked highly by both methods rises to the top regardless of raw score magnitude.

**Redis cache** uses a two-tier strategy. The exact tier normalises incoming queries before lookup so minor variations like punctuation and casing don't cause unnecessary cache misses; entries expire after 1 hour via TTL. The semantic tier embeds queries with SBERT and searches a RedisVL vector index — paraphrased queries above the similarity threshold return cached results without a full search.

---

## Example Queries

| Query | Expected top result |
|---|---|
| `how to reverse a list` | How do I reverse a list in Python? |
| `NullPointerException java` | NullPointerException when accessing object |
| `my loop never stops` | How to break out of an infinite loop |
| `combine two tables sql` | SQL JOIN syntax explained |

---

## Requirements

```
fastapi
uv
sentence-transformers
faiss-cpu
bm25s
redis
redisvl
pandas
numpy
```

---

## Future Work

- Distributed sharding across multiple FAISS nodes with coordinator fan-out
- etcd-based service discovery for shard registry
- Fine-tune SBERT on SO question-duplicate pairs for domain-specific embeddings