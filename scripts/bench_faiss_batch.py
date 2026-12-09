"""How much does batching FAISS searches help on your real index?

Uses vectors from app/output/so_embeddings.npy as queries, so no model is
needed. Compares FAISS's default behaviour with a lowered BLAS threshold (the
setting FAISS_BLAS_THRESHOLD controls in .env).

Run from the project root:
    uv run python scripts/bench_faiss_batch.py
"""

import json
import os
import statistics
import sys
import time

import faiss
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))

from dotenv import find_dotenv, load_dotenv  # noqa: E402

load_dotenv(find_dotenv(usecwd=True), override=False)

FAISS_PATH = os.path.join(ROOT, "app", "output", "so_index_flat.faiss")
EMB_PATH = os.path.join(ROOT, "app", "output", "so_embeddings.npy")
TOP_K = 5
SIZES = [1, 4, 8, 16, 32, 64]
REPEATS = 30


def bench(index, queries, size):
    times = []
    for r in range(REPEATS):
        start = (r * size) % (len(queries) - size)
        batch = np.ascontiguousarray(queries[start : start + size])
        t = time.perf_counter()
        index.search(batch, TOP_K)
        times.append((time.perf_counter() - t) * 1000)
    med = statistics.median(times)
    return {
        "batch_size": size,
        "batch_ms_p50": round(med, 2),
        "ms_per_query": round(med / size, 3),
        "queries_per_s": round(size / (med / 1000), 1),
    }


def table(title, rows):
    print(f"\n=== {title} ===")
    cols = ["batch_size", "batch_ms_p50", "ms_per_query", "queries_per_s"]
    w = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(x) for c, x in zip(cols, w)))
    print("  ".join("-" * x for x in w))
    for r in rows:
        print("  ".join(str(r[c]).ljust(x) for c, x in zip(cols, w)))


def main():
    threads = int(os.getenv("TORCH_NUM_THREADS", max(1, (os.cpu_count() or 1) // 2)))
    faiss.omp_set_num_threads(threads)
    index = faiss.read_index(FAISS_PATH)
    queries = np.load(EMB_PATH).astype("float32")
    print(f"index: {index.ntotal} vectors, dim {index.d}; faiss threads: {threads}")

    for _ in range(20):  # warm-up
        index.search(queries[:8], TOP_K)

    report = {"threads": threads}

    default = int(faiss.cvar.distance_compute_blas_threshold)
    report["default_blas_threshold"] = default
    report["default"] = [bench(index, queries, s) for s in SIZES]
    table(f"FAISS default (BLAS threshold = {default})", report["default"])

    faiss.cvar.distance_compute_blas_threshold = 1
    report["blas_always"] = [bench(index, queries, s) for s in SIZES]
    table("BLAS threshold = 1 (matrix-multiply search for every batch)", report["blas_always"])
    faiss.cvar.distance_compute_blas_threshold = default

    out_dir = os.path.join(ROOT, "bench_results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "faiss-batch.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
