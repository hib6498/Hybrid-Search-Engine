"""Inference micro-benchmark for the hybrid search engine.

Run from the project root (needs the indexes from build_indexes.py for the
search sections; the encoder sections work without them):

    uv run python scripts/bench_inference.py --label torch-cpu
    uv run python scripts/bench_inference.py --label torch-gpu-fp16 --device cuda --fp16

Results are printed as tables and saved to bench_results/<label>.json so later
phases can be compared with the same script.
"""

import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
APP_DIR = os.path.join(ROOT, "app")
sys.path.insert(0, APP_DIR)  # so `lib.search_index` imports like it does in the app

from dotenv import find_dotenv, load_dotenv  # noqa: E402

load_dotenv(find_dotenv(usecwd=True), override=False)

DATA_PATH = os.path.join(APP_DIR, "data", "so_cleaned.csv")
BM25_PATH = os.path.join(APP_DIR, "output", "so_bm25_index")
FAISS_PATH = os.path.join(APP_DIR, "output", "so_index_flat.faiss")
TOP_K = 5


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def pct(values_ms, p):
    return float(np.percentile(values_ms, p))


def summarize(values_ms):
    return {
        "n": len(values_ms),
        "mean_ms": round(statistics.fmean(values_ms), 2),
        "p50_ms": round(pct(values_ms, 50), 2),
        "p95_ms": round(pct(values_ms, 95), 2),
        "p99_ms": round(pct(values_ms, 99), 2),
    }


def print_table(title, rows, columns):
    print(f"\n=== {title} ===")
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(columns, widths)))


def load_queries(n, seed):
    df = pd.read_csv(DATA_PATH, usecols=["Title"])
    titles = df["Title"].dropna().astype(str).tolist()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(titles), size=min(n, len(titles)), replace=False)
    return [titles[i] for i in idx]


def build_model(args):
    import torch
    from sentence_transformers import SentenceTransformer

    threads = int(os.getenv("TORCH_NUM_THREADS", max(1, (os.cpu_count() or 1) // 2)))
    torch.set_num_threads(threads)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("DEVICE=cuda requested but torch.cuda.is_available() is False")

    model = SentenceTransformer(args.model, device=device)
    if args.fp16:
        if device != "cuda":
            print("note: --fp16 ignored on CPU (use int8 via ONNX in Phase 1)")
        else:
            model.half()

    info = {
        "backend": "torch",
        "device": device,
        "fp16": bool(args.fp16 and device == "cuda"),
        "torch_threads": threads,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }
    print(f"Model ready: {info}")
    return model, info


def make_encode(model):
    def encode(texts):
        # same call the app makes, so results are comparable
        return model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

    return encode


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def bench_single(encode, queries):
    times = []
    for q in queries:
        t = time.perf_counter()
        encode(q)
        times.append((time.perf_counter() - t) * 1000)
    return summarize(times)


def bench_batches(encode, queries, sizes, repeats):
    rows = []
    for size in sizes:
        batch = (queries * ((size // len(queries)) + 1))[:size]
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            encode(batch)
            times.append((time.perf_counter() - t) * 1000)
        med = statistics.median(times)
        rows.append(
            {
                "batch_size": size,
                "batch_ms_p50": round(med, 2),
                "ms_per_query": round(med / size, 3),
                "queries_per_s": round(size / (med / 1000), 1),
            }
        )
    return rows


def bench_locked_concurrency(encode, queries, concurrency_levels, calls_per_thread):
    """Reproduces the app: every encode goes through one global lock."""
    lock = threading.Lock()
    rows = []
    for conc in concurrency_levels:
        latencies = []
        lat_lock = threading.Lock()

        def worker(seed):
            rng = np.random.default_rng(seed)
            local = []
            for _ in range(calls_per_thread):
                q = queries[int(rng.integers(len(queries)))]
                t = time.perf_counter()  # latency includes time waiting for the lock
                with lock:
                    encode(q)
                local.append((time.perf_counter() - t) * 1000)
            with lat_lock:
                latencies.extend(local)

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            list(pool.map(worker, range(conc)))
        wall = time.perf_counter() - start

        s = summarize(latencies)
        s["concurrency"] = conc
        s["throughput_qps"] = round(len(latencies) / wall, 1)
        rows.append(s)
    return rows


def bench_search_parts(queries, vecs, repeats_queries):
    """Time FAISS, BM25 and row building separately, plus the app's real functions."""
    import bm25s
    import faiss

    if not (os.path.exists(FAISS_PATH) and os.path.exists(BM25_PATH)):
        print("\n(skipping search sections: run scripts/build_indexes.py first)")
        return None

    from lib.search_index import search_keyword, search_semantic

    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    faiss_index = faiss.read_index(FAISS_PATH)
    bm25 = bm25s.BM25.load(BM25_PATH, mmap=True)

    qs = queries[:repeats_queries]
    vs = vecs[:repeats_queries]

    def timed(fn):
        out = []
        for i in range(len(qs)):
            t = time.perf_counter()
            fn(i)
            out.append((time.perf_counter() - t) * 1000)
        return summarize(out)

    # warm-up
    for i in range(min(10, len(qs))):
        faiss_index.search(vs[i].reshape(1, -1), TOP_K)

    results = {}
    results["faiss_search_only"] = timed(
        lambda i: faiss_index.search(vs[i].reshape(1, -1), TOP_K)
    )

    idx_lists = [faiss_index.search(v.reshape(1, -1), TOP_K)[1][0] for v in vs]

    def rows_only(i):
        for rank, idx in enumerate(idx_lists[i]):
            row = df.iloc[int(idx)]
            _ = {
                "id": int(idx),
                "title": row["Title"],
                "tags": str(row["Tags"]),
                "rank": rank,
            }

    results["df_iloc_rows_only"] = timed(rows_only)
    results["search_semantic_full(vec given)"] = timed(
        lambda i: search_semantic(faiss_index, df, TOP_K, vs[i])
    )

    results["search_keyword_full"] = timed(
        lambda i: search_keyword(bm25, df, qs[i], TOP_K)
    )
    return results


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument(
        "--device", default=os.getenv("DEVICE", "cpu"), choices=["cpu", "cuda", "auto"]
    )
    ap.add_argument(
        "--fp16",
        action="store_true",
        default=os.getenv("USE_FP16", "false").lower() in ("1", "true", "yes"),
    )
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calls-per-thread", type=int, default=30)
    ap.add_argument("--skip-search", action="store_true")
    args = ap.parse_args()

    queries = load_queries(args.n_queries, args.seed)
    model, info = build_model(args)
    encode = make_encode(model)

    print("Warming up...")
    for q in queries[:20]:
        encode(q)
    encode(queries[:32])

    report = {"label": args.label, "env": info}

    print("Benchmarking single-query encode...")
    report["encode_single"] = bench_single(encode, queries)
    print_table(
        "Encode, one query at a time (no contention)",
        [report["encode_single"]],
        ["n", "mean_ms", "p50_ms", "p95_ms", "p99_ms"],
    )

    print("Benchmarking batches...")
    report["encode_batches"] = bench_batches(
        encode, queries, [1, 8, 32, 64], repeats=10
    )
    print_table(
        "Encode, batched",
        report["encode_batches"],
        ["batch_size", "batch_ms_p50", "ms_per_query", "queries_per_s"],
    )

    print("Benchmarking concurrency behind a global lock (what the app does today)...")
    report["encode_locked_concurrency"] = bench_locked_concurrency(
        encode, queries, [1, 8, 32], args.calls_per_thread
    )
    print_table(
        "Encode under concurrency, single global lock",
        report["encode_locked_concurrency"],
        ["concurrency", "n", "p50_ms", "p95_ms", "p99_ms", "throughput_qps"],
    )

    if not args.skip_search:
        n = min(200, len(queries))
        vecs = encode(queries[:n])
        parts = bench_search_parts(queries, vecs, n)
        if parts:
            report["search_parts"] = parts
            rows = [{"step": k, **v} for k, v in parts.items()]
            print_table(
                "Search pieces (single caller, top_k=5)",
                rows,
                ["step", "n", "mean_ms", "p50_ms", "p95_ms", "p99_ms"],
            )

    out_dir = os.path.join(ROOT, "bench_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.label}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
