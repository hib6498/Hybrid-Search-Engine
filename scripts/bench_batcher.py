"""Benchmark the BatchedEncoder under concurrency, no Redis needed.

Compare with the 'encode under concurrency, single global lock' table that
bench_inference.py produced in Phase 0.

Run from the project root (settings come from .env: DEVICE, USE_FP16, BATCH_*):

    uv run python scripts/bench_batcher.py --label batcher-cpu
    uv run python scripts/bench_batcher.py --label batcher-gpu-fp16     # with DEVICE=cuda USE_FP16=true in .env

Flags override .env, e.g. --max-wait-ms 0 --max-batch 64.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
APP_DIR = os.path.join(ROOT, "app")
sys.path.insert(0, APP_DIR)

from dotenv import find_dotenv, load_dotenv  # noqa: E402

load_dotenv(find_dotenv(usecwd=True), override=False)

from config.config import (  # noqa: E402
    BATCH_MAX_SIZE,
    BATCH_MAX_WAIT_MS,
    DEVICE,
    SBERT_MODEL,
    USE_FP16,
)
from lib.batch_encoder import BatchedEncoder  # noqa: E402
from lib.search_index import encode_batch  # noqa: E402

DATA_PATH = os.path.join(APP_DIR, "data", "so_cleaned.csv")


def load_queries(n, seed=42):
    titles = pd.read_csv(DATA_PATH, usecols=["Title"])["Title"].dropna().astype(str).tolist()
    rng = np.random.default_rng(seed)
    return [titles[i] for i in rng.choice(len(titles), size=min(n, len(titles)), replace=False)]


def build_model(device, fp16):
    import torch
    from sentence_transformers import SentenceTransformer

    threads = int(os.getenv("TORCH_NUM_THREADS", max(1, (os.cpu_count() or 1) // 2)))
    torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("DEVICE=cuda requested but torch.cuda.is_available() is False")
    model = SentenceTransformer(SBERT_MODEL, device=device)
    is_fp16 = bool(fp16 and device.startswith("cuda"))
    if is_fp16:
        model.half()
    info = {"device": device, "fp16": is_fp16, "torch_threads": threads}
    print(f"Model ready: {info}")
    return model, info


def table(title, rows, cols):
    print(f"\n=== {title} ===")
    w = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    print("  ".join(c.ljust(x) for c, x in zip(cols, w)))
    print("  ".join("-" * x for x in w))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(x) for c, x in zip(cols, w)))


async def run_level(encoder, queries, concurrency, calls_per_task):
    before = encoder.stats()
    latencies = []

    async def worker(seed):
        rng = np.random.default_rng(seed)
        for _ in range(calls_per_task):
            q = queries[int(rng.integers(len(queries)))]
            t = time.perf_counter()
            await encoder.encode(q)
            latencies.append((time.perf_counter() - t) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(concurrency)))
    wall = time.perf_counter() - start
    after = encoder.stats()

    batches = after["batches"] - before["batches"]
    items = after["items"] - before["items"]
    return {
        "concurrency": concurrency,
        "n": len(latencies),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "throughput_qps": round(len(latencies) / wall, 1),
        "avg_batch": round(items / max(1, batches), 2),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="batcher")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--fp16", action="store_true", default=USE_FP16)
    ap.add_argument("--max-batch", type=int, default=BATCH_MAX_SIZE)
    ap.add_argument("--max-wait-ms", type=float, default=BATCH_MAX_WAIT_MS)
    ap.add_argument("--calls-per-task", type=int, default=30)
    ap.add_argument("--levels", default="1,8,32,128")
    args = ap.parse_args()

    queries = load_queries(400)
    model, info = build_model(args.device, args.fp16)

    print("Warming up...")
    for size in (1, 8, args.max_batch):
        encode_batch(model, queries[:size])

    encoder = BatchedEncoder(
        lambda texts: encode_batch(model, texts),
        max_batch_size=args.max_batch,
        max_wait_ms=args.max_wait_ms,
    )
    await encoder.start()

    # correctness: batched output must match a direct encode
    sample = queries[:20]
    direct = encode_batch(model, sample)
    batched = np.stack(await asyncio.gather(*(encoder.encode(q) for q in sample)))
    max_diff = float(np.abs(direct - batched).max())
    cos = float((direct * batched).sum(axis=1).min())
    print(f"Correctness: max |diff| = {max_diff:.2e}, min cosine = {cos:.5f}")

    rows = []
    for level in [int(x) for x in args.levels.split(",")]:
        rows.append(await run_level(encoder, queries, level, args.calls_per_task))
    table(
        f"Batched encoder (max_batch={args.max_batch}, max_wait={args.max_wait_ms} ms)",
        rows,
        ["concurrency", "n", "p50_ms", "p95_ms", "p99_ms", "throughput_qps", "avg_batch"],
    )
    await encoder.stop()

    out_dir = os.path.join(ROOT, "bench_results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.label}.json")
    with open(path, "w") as f:
        json.dump(
            {
                "label": args.label,
                "env": info,
                "max_batch": args.max_batch,
                "max_wait_ms": args.max_wait_ms,
                "correctness": {"max_abs_diff": max_diff, "min_cosine": cos},
                "levels": rows,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {path}")


if __name__ == "__main__":
    asyncio.run(main())
