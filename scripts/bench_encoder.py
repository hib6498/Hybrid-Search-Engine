"""Compare the PyTorch and ONNX encoders on speed and on what they retrieve.

Run from the repo root after build_indexes.py, with the onnx extra installed:

    uv run --extra onnx python scripts/bench_encoder.py

DEVICE and USE_FP16 come from .env, so PyTorch is measured as the server runs
it. For each ONNX file:
  recall@5        overlap with the PyTorch top 5 over the stored embeddings
  min cosine      the least similar pair of PyTorch and ONNX vectors
  threshold flips share of reworded queries whose semantic-cache decision
                  (similarity >= threshold) differs from PyTorch
Results are saved to bench_results/encoder.csv.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

from bench_index import APP_DIR, ROOT, make_queries, recall

sys.path.insert(0, APP_DIR)

import faiss  # noqa: E402

from config.config import (  # noqa: E402
    DEVICE,
    EMB_PATH,
    SBERT_MODEL,
    SEMANTIC_THRESHOLD,
    USE_FP16,
)
from lib.encoder import load_encoder, resolve_device  # noqa: E402
from lib.search_index import encode_batch  # noqa: E402


def time_batches(model, queries: list[str], size: int, seconds: float) -> dict:
    latencies = []
    stop_at = time.perf_counter() + seconds
    start = 0
    while time.perf_counter() < stop_at:
        batch = queries[start : start + size]
        if len(batch) < size:
            start = 0
            continue
        t = time.perf_counter()
        encode_batch(model, batch)
        latencies.append((time.perf_counter() - t) * 1000)
        start += size
    return {
        f"b{size}_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        f"b{size}_qps": round(size * len(latencies) / (sum(latencies) / 1000)),
    }


def encode_all(model, queries: list[str]) -> np.ndarray:
    return np.vstack([encode_batch(model, queries[i : i + 32]) for i in range(0, len(queries), 32)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx-files", nargs="+", help="files in the model's onnx/ folder")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p.add_argument("--queries", type=int, default=4000)
    p.add_argument("--seconds", type=float, default=5.0, help="per batch size")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = resolve_device(DEVICE)
    files = args.onnx_files or (
        ["model_O4.onnx", "model_O3.onnx"]
        if device.startswith("cuda")
        else ["model_O3.onnx", "model_quint8_avx2.onnx", "model_qint8_avx512_vnni.onnx"]
    )

    queries = make_queries(args.queries, args.seed)
    half = len(queries) // 2  # titles, then the reworded version of each
    embeddings = np.load(os.path.join(APP_DIR, EMB_PATH)).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    candidates = [("torch", "fp16" if USE_FP16 and device.startswith("cuda") else "fp32")]
    candidates += [("onnx", name) for name in files]

    rows, reference = [], None
    for backend, variant in candidates:
        model = load_encoder(
            SBERT_MODEL, backend, device, USE_FP16, variant if backend == "onnx" else ""
        )
        for size in args.batch_sizes:  # first call of each shape is slow
            encode_batch(model, queries[:size])
        vectors = encode_all(model, queries)
        found = index.search(vectors, 5)[1]
        hits = (vectors[:half] * vectors[half:]).sum(axis=1) >= SEMANTIC_THRESHOLD
        if reference is None:
            reference = (vectors, found, hits)
        row = {
            "backend": backend,
            "variant": variant,
            "recall": round(recall(found, reference[1]), 4),
            "min_cosine": round(float((vectors * reference[0]).sum(axis=1).min()), 4),
            "threshold_flips": round(float((hits != reference[2]).mean()), 4),
        }
        for size in args.batch_sizes:
            row.update(time_batches(model, queries, size, args.seconds))
        print("  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        rows.append(row)
        del model

    out = os.path.join(ROOT, "bench_results", "encoder.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDevice: {device}. Saved {out}")


if __name__ == "__main__":
    main()
