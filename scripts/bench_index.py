"""Compare FAISS index types on recall and speed, without a running server.

Run from the repo root after build_indexes.py:

    uv run python scripts/bench_index.py

Queries are dataset titles and reworded versions of them. recall@k is the share
of the exact (flat L2) top k that an index also returns. Throughput is measured
with several threads searching at once, one OpenMP thread each, as the server
does. Results are printed and saved to bench_results/index.csv.
"""

import argparse
import csv
import os
import random
import re
import sys
import threading
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
APP_DIR = os.path.join(ROOT, "app")
sys.path.insert(0, APP_DIR)

import faiss  # noqa: E402

from config.config import DEVICE, EMB_PATH, SBERT_MODEL  # noqa: E402
from lib.faiss_index import build_index, set_search_params  # noqa: E402

DATA_PATH = os.path.join(APP_DIR, "data", "so_cleaned.csv")
STOPWORDS = {"a", "an", "the", "to", "in", "of", "on", "for", "is", "how", "do", "i", "with"}

# (index type, setting name, values to try)
CANDIDATES = [
    ("flat", None, [None]),
    ("flat_ip", None, [None]),
    ("hnsw", "FAISS_EF_SEARCH", [16, 32, 64, 128, 256]),
    ("ivf", "FAISS_NPROBE", [4, 8, 16, 32, 64]),
]


def reword(title: str, rng: random.Random) -> str:
    words = re.sub(r"[?!.]+$", "", title.lower()).split()
    style = rng.randrange(4)
    if style == 0:
        return "how to " + " ".join(words)
    if style == 1:
        return " ".join(words) + " help"
    if style == 2:
        return " ".join(w for w in words if w not in STOPWORDS) or title
    if len(words) > 2:
        del words[rng.randrange(len(words))]
    return " ".join(words)


def make_queries(count: int, seed: int) -> list[str]:
    titles = pd.read_csv(DATA_PATH, usecols=["Title"])["Title"].dropna().astype(str).tolist()
    rng = random.Random(seed)
    picked = rng.sample(titles, min(count // 2, len(titles)))
    return picked + [reword(t, rng) for t in picked]


def embed(queries: list[str]) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = DEVICE
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(SBERT_MODEL, device=device)
    return model.encode(
        queries, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def throughput(index, queries: np.ndarray, k: int, threads: int, seconds: float) -> float:
    done = [0] * threads
    stop_at = time.perf_counter() + seconds

    def work(worker: int):
        faiss.omp_set_num_threads(1)
        i = worker
        while time.perf_counter() < stop_at:
            index.search(queries[i % len(queries)].reshape(1, -1), k)
            done[worker] += 1
            i += threads

    pool = [threading.Thread(target=work, args=(n,)) for n in range(threads)]
    started = time.perf_counter()
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return sum(done) / (time.perf_counter() - started)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queries", type=int, default=4000)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--threads", type=int, default=16, help="concurrent searching threads")
    p.add_argument("--seconds", type=float, default=5.0, help="throughput test length")
    p.add_argument("--min-recall", type=float, default=0.98)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    embeddings = np.load(os.path.join(APP_DIR, EMB_PATH)).astype("float32")
    queries = embed(make_queries(args.queries, args.seed))
    faiss.omp_set_num_threads(1)
    exact = build_index("flat", embeddings)
    truth = exact.search(queries, args.top_k)[1]

    rows = []
    for kind, setting, values in CANDIDATES:
        faiss.omp_set_num_threads(os.cpu_count() or 1)
        started = time.perf_counter()
        index = build_index(kind, embeddings)
        build_s = time.perf_counter() - started
        size_mb = faiss.serialize_index(index).nbytes / 1e6
        faiss.omp_set_num_threads(1)
        for value in values:
            set_search_params(index, value, value)
            latencies, found = [], []
            for q in queries:
                t = time.perf_counter()
                _, ids = index.search(q.reshape(1, -1), args.top_k)
                latencies.append((time.perf_counter() - t) * 1000)
                found.append(ids[0])
            row = {
                "index": kind,
                "setting": f"{setting}={value}" if setting else "-",
                "recall": round(recall(np.array(found), truth), 4),
                "p50_ms": round(float(np.percentile(latencies, 50)), 3),
                "p99_ms": round(float(np.percentile(latencies, 99)), 3),
                "searches_per_s": round(throughput(index, queries, args.top_k, args.threads, args.seconds)),
                "size_mb": round(size_mb, 1),
                "build_s": round(build_s, 1),
            }
            print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            rows.append(row)

    out = os.path.join(ROOT, "bench_results", "index.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(queries)} queries, {len(embeddings)} vectors. Fastest of each type with recall >= {args.min_recall}:")
    for kind, _, _ in CANDIDATES:
        good = [r for r in rows if r["index"] == kind and r["recall"] >= args.min_recall]
        if good:
            best = max(good, key=lambda r: r["searches_per_s"])
            print(f"  {kind:<8} {best['setting']:<22} recall {best['recall']:.4f}  {best['searches_per_s']} searches/s")
        else:
            print(f"  {kind:<8} never reached it")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
