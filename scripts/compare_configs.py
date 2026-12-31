"""Sweep several server configurations and compare them side by side.

Redis must already be running. Run from the repo root:

  uv run python scripts/compare_configs.py --scenario cold

Configurations take turns, and the order is reversed on every other repeat, so
slow drift in the machine does not favour one of them. Each one is measured on
top of the settings in .env. Results go to sweep_results/configs/<scenario>/,
and comparison.csv there is rewritten after every run.
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys

from ab_runs import ROOT

FOUR_WORKERS = ["WEB_CONCURRENCY=4", "TORCH_NUM_THREADS=1"]

CONFIGS: dict[str, list[str]] = {
    "baseline": [],
    "workers4": FOUR_WORKERS,
    "workers4-pool2": [*FOUR_WORKERS, "SEARCH_THREADS=2"],
    "workers4-pool4": [*FOUR_WORKERS, "SEARCH_THREADS=4"],
    "workers6": ["WEB_CONCURRENCY=6", "TORCH_NUM_THREADS=1"],
    "index-flat": [*FOUR_WORKERS, "FAISS_INDEX=flat"],
    "index-flat_ip": [*FOUR_WORKERS, "FAISS_INDEX=flat_ip"],
    "index-hnsw": [*FOUR_WORKERS, "FAISS_INDEX=hnsw"],
    "index-ivf": [*FOUR_WORKERS, "FAISS_INDEX=ivf"],
    "encoder-torch": [*FOUR_WORKERS, "ENCODER_BACKEND=torch"],
    "encoder-onnx": [*FOUR_WORKERS, "ENCODER_BACKEND=onnx"],
}

for name, pipeline, algo in (
    ("request-base", "false", "flat"),
    ("request-pipeline", "true", "flat"),
    ("request-hnsw", "false", "hnsw"),
    ("request-both", "true", "hnsw"),
):
    CONFIGS[name] = [
        *FOUR_WORKERS,
        f"REDIS_PIPELINE={pipeline}",
        f"SEMANTIC_INDEX_ALGO={algo}",
    ]

GROUPS = {
    "threads": [
        n for n in CONFIGS if not n.startswith(("index-", "encoder-", "request-"))
    ],
    "index": [n for n in CONFIGS if n.startswith("index-")],
    "encoder": [n for n in CONFIGS if n.startswith("encoder-")],
    "request": [n for n in CONFIGS if n.startswith("request-")],
}


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scenario", choices=["cold", "mixed"], default="cold")
    p.add_argument("--concurrency", type=int, nargs="+", default=[8, 32, 64])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--duration", type=int, default=45)
    p.add_argument("--group", choices=list(GROUPS), default="threads")
    p.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGS),
        help="override the group; the first one is the reference",
    )
    args = p.parse_args()
    args.configs = args.configs or GROUPS[args.group]

    base = ROOT / "sweep_results" / "configs" / args.scenario
    base.mkdir(parents=True, exist_ok=True)
    results: dict[tuple[str, int], list[dict]] = {}
    devices: set[str] = set()

    for repeat in range(1, args.repeats + 1):
        names = args.configs if repeat % 2 else args.configs[::-1]
        for name in names:
            out = base / name / f"r{repeat}"
            print(f"\n##### {name}, repeat {repeat} #####", flush=True)
            command = [
                sys.executable, str(ROOT / "scripts" / "sweep.py"),
                "--scenario", args.scenario,
                "--duration", str(args.duration),
                "--concurrency", *map(str, args.concurrency),
                "--out", str(out),
            ]
            if CONFIGS[name]:
                command += ["--env", *CONFIGS[name]]
            if subprocess.run(command, cwd=ROOT).returncode != 0:
                print(f"[compare] {name} repeat {repeat} failed; skipping it")
                continue
            for row in read_rows(out / "summary.csv"):
                key = (name, int(row["concurrency"]))
                results.setdefault(key, []).append(row)
            for health_file in out.glob("health_*.json"):
                health = json.loads(health_file.read_text())
                devices.add(health.get("encoder", {}).get("device", "unknown"))
            write_comparison(base / "comparison.csv", args, results)

    print(f"\nEncoder device: {', '.join(sorted(devices)) or 'unknown'}")
    if (base / "comparison.csv").exists():
        print((base / "comparison.csv").read_text())
    print(f"Saved in {base}")


def write_comparison(path, args, results) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["config", "concurrency", "runs", "rps", "rps_vs_first_pct",
             "p99_ms", "failures"]
        )
        for name in args.configs:
            for n in args.concurrency:
                rows = results.get((name, n))
                if not rows:
                    continue
                rps = statistics.median(float(r["rps"]) for r in rows)
                base_rows = results.get((args.configs[0], n))
                change = ""
                if base_rows:
                    ref = statistics.median(float(r["rps"]) for r in base_rows)
                    change = f"{(rps / ref - 1) * 100:+.1f}"
                writer.writerow(
                    [name, n, len(rows), f"{rps:.1f}", change,
                     f"{statistics.median(float(r['p99']) for r in rows):.0f}",
                     sum(int(r["failures"]) for r in rows)]
                )


if __name__ == "__main__":
    main()
