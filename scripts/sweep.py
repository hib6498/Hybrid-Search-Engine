"""Find the concurrency at which throughput stops improving.

A database pool is small and every connection is busy all the time, so the
useful question is "how many connections does the server need before more of
them only add latency?". This script answers it: for each concurrency level it
starts a fresh server, clears the cache, drives that many always-busy
connections (scripts/closed_loop.py) and records throughput and latency.

Redis must already be running. Run from the repo root with the project's
interpreter so the server and Locust share one environment:

  uv run python scripts/sweep.py --scenario cold \\
      --env OMP_NUM_THREADS=1 KEYWORD_SEMANTIC_CACHE=false

Overrides in --env reach both the server and the load generator as real
environment variables, which win over .env.

The "timed" column is the share of in-app request time covered by the per-stage
timings. Those averages are printed after the summary and saved to stages.csv.
With more than one worker they describe only the worker that answered /health.

The "client gap" column is concurrency / throughput minus the mean latency: the
time a connection spends outside the server's answer. If it is large next to
the latency, the load generator (not the server) limited that level.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from ab_runs import (
    ROOT,
    http,
    parse_pairs,
    require_free_port,
    start_server,
    stop_server,
    wait_ready,
)


def run_level(concurrency: int, repeat: int, args, out: Path, env: dict) -> dict:
    label = f"c{concurrency}_r{repeat}"
    base = f"http://localhost:{args.port}"
    require_free_port(base, args.port)
    server, log_file = start_server(
        args.port, args.limit_concurrency, env, out / f"server_{label}.log"
    )
    try:
        workers = int(env.get("WEB_CONCURRENCY") or 1)
        health = wait_ready(base, server, args.startup_timeout, workers)
        if server.poll() is not None:
            raise RuntimeError("the server started by this run is not running")
        if health.get("cache", {}).get("status") != "ok":
            raise RuntimeError("Redis cache is not available; start Redis first")
        http("DELETE", f"{base}/cache")
        client_env = {**env, "SCENARIO": args.scenario, "MODE": args.mode}
        subprocess.run(
            [
                sys.executable, "-m", "locust",
                "-f", str(ROOT / "scripts" / "closed_loop.py"),
                "--host", base, "--headless",
                # All connections open at once; stats restart once they are up,
                # so connection set-up is not part of the measurement.
                "-u", str(concurrency), "-r", str(concurrency),
                "-t", f"{args.duration + 3}s", "--reset-stats",
                "--only-summary", "--csv", str(out / label),
            ],
            cwd=ROOT,
            env=client_env,
        )
        final = json.loads(http("GET", f"{base}/health"))
        (out / f"health_{label}.json").write_text(json.dumps(final))
    finally:
        stop_server(server)
        log_file.close()
    return read_level(concurrency, repeat, label, out)


def read_level(concurrency: int, repeat: int, label: str, out: Path) -> dict:
    with open(out / f"{label}_stats.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    agg = next(r for r in rows if r["Name"] == "Aggregated")
    total = int(agg["Request Count"])
    computed = sum(
        int(r["Request Count"]) for r in rows if r["Name"] == "/search [computed]"
    )
    rps = float(agg["Requests/s"])
    avg = float(agg["Average Response Time"])
    return {
        "concurrency": concurrency,
        "repeat": repeat,
        "requests": total,
        "failures": int(agg["Failure Count"]),
        "rps": rps,
        "median": float(agg["Median Response Time"]),
        "avg": avg,
        "p95": float(agg["95%"]),
        "p99": float(agg["99%"]),
        "computed_pct": 100.0 * computed / total if total else 0.0,
        "client_gap": (concurrency / rps * 1000.0 - avg) if rps > 0 else float("nan"),
        "coverage": coverage_pct(
            json.loads((out / f"health_{label}.json").read_text()).get("stages", {})
        ),
    }


# Steps of a request that do not overlap one another. Everything else is nested
# inside one of these or runs in the background.
REQUEST_STAGES = (
    "http.before_handler",
    "cache.exact_lookup",
    "cache.embed",
    "cache.semantic_lookup",
    "cache.lock_acquire",
    "cache.exact_recheck",
    "cache.compute",
    "cache.exact_write",
    "cache.lock_release",
    "cache.lock_backoff",
    "cache.waiter_poll",
    "search.response",
    "http.serialize",
)


def coverage_pct(stages: dict) -> float:
    """Share of the total in-app request time that the request stages add up to."""

    def total(name: str) -> float:
        stage = stages.get(name)
        return stage["avg_ms"] * stage["count"] if stage else 0.0

    whole = total("http.search")
    if not whole:
        return float("nan")
    return 100.0 * sum(total(name) for name in REQUEST_STAGES) / whole


def read_stages(concurrency: int, repeat: int, out: Path) -> list[dict]:
    health = json.loads((out / f"health_c{concurrency}_r{repeat}.json").read_text())
    return [
        {"concurrency": concurrency, "repeat": repeat, "stage": name, **values}
        for name, values in health.get("stages", {}).items()
    ]


def print_stages(rows: list[dict]) -> None:
    levels = sorted({r["concurrency"] for r in rows})
    cells: dict[tuple[str, int], list[float]] = {}
    for r in rows:
        cells.setdefault((r["stage"], r["concurrency"]), []).append(r["avg_ms"])
    print("\nAverage ms per stage by concurrency (median of repeats):")
    print(f"{'stage':<28}" + "".join(f"{n:>9}" for n in levels))
    for stage in sorted({r["stage"] for r in rows}):
        line = f"{stage:<28}"
        for n in levels:
            values = cells.get((stage, n))
            line += f"{statistics.median(values):>9.2f}" if values else f"{'-':>9}"
        print(line)


def print_table(results: list[dict]) -> None:
    print(
        f"\n{'conc':>5}{'run':>4}{'req/s':>9}{'median':>8}{'avg':>7}{'p95':>7}{'p99':>7}"
        f"{'fail':>6}{'computed%':>11}{'client gap':>12}{'timed':>8}"
    )
    for r in results:
        print(
            f"{r['concurrency']:>5}{r['repeat']:>4}{r['rps']:>9.1f}{r['median']:>8.0f}"
            f"{r['avg']:>7.0f}{r['p95']:>7.0f}{r['p99']:>7.0f}{r['failures']:>6}"
            f"{r['computed_pct']:>10.0f}%{r['client_gap']:>10.1f}ms{r['coverage']:>7.0f}%"
        )


def summarise(results: list[dict]) -> None:
    by_level: dict[int, list[dict]] = {}
    for r in results:
        by_level.setdefault(r["concurrency"], []).append(r)
    medians = {
        n: statistics.median(r["rps"] for r in runs) for n, runs in by_level.items()
    }
    best = max(medians.values())
    # The smallest pool that reaches nearly the best throughput is the sensible
    # operating point: anything larger only queues work inside the server.
    knee = min(n for n, rps in medians.items() if rps >= 0.9 * best)
    print(f"\nBest throughput (median of repeats): {best:.1f} req/s")
    print(f"Smallest concurrency within 10% of the best: {knee}")
    clean = [n for n, runs in by_level.items() if all(r["failures"] == 0 for r in runs)]
    if len(clean) != len(by_level):
        print("Levels with failures:", sorted(set(by_level) - set(clean)))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--scenario", choices=["cold", "mixed"], default="cold")
    p.add_argument(
        "--mode",
        choices=["mixed", "hybrid", "semantic", "keyword"],
        default="mixed",
        help="mixed = 60/20/20 split; or isolate one retrieval mode",
    )
    p.add_argument("--duration", type=int, default=45, help="measured seconds per level")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--env", nargs="*", default=[], help="KEY=VALUE for server and client")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--limit-concurrency", type=int, default=1024)
    p.add_argument("--startup-timeout", type=float, default=240.0)
    p.add_argument("--out", default="sweep_results")
    args = p.parse_args()

    env = {**os.environ, **parse_pairs(args.env)}
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for repeat in range(1, args.repeats + 1):
        for n in args.concurrency:
            print(f"\n=== concurrency {n} (repeat {repeat}) ===", flush=True)
            results.append(run_level(n, repeat, args, out, env))

    results.sort(key=lambda r: (r["concurrency"], r["repeat"]))
    print_table(results)
    summarise(results)

    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    stage_rows = [
        row
        for r in results
        for row in read_stages(r["concurrency"], r["repeat"], out)
    ]
    if stage_rows:
        with open(out / "stages.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stage_rows[0]))
            writer.writeheader()
            writer.writerows(stage_rows)
        print_stages(stage_rows)
    print(f"\nFiles are in {out}")


if __name__ == "__main__":
    main()
