"""Alternate two server configurations over several repeats and summarise.

Each run starts a fresh server process, so no in-process state (such as the
query-vector cache) carries over, flushes the Redis cache, runs Locust, and saves
the Locust CSVs and the /health JSON. Alternating A and B, and swapping which
goes first on every repeat, spreads slow drift in the machine (thermals,
background load) across both configurations instead of pinning it on one.

Redis must already be running. Run from the repo root with the project's
interpreter, so the server and Locust use the same environment:

  uv run python scripts/ab_runs.py \
      --a KEYWORD_SEMANTIC_CACHE=true --b KEYWORD_SEMANTIC_CACHE=false \
      --repeats 3 --env OMP_NUM_THREADS=1

Overrides are passed as real environment variables, which win over .env, so a
stale value in .env cannot leak into a run.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def http(method: str, url: str, timeout: float = 5.0) -> bytes:
    request = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def parse_pairs(items: list[str]) -> dict[str, str]:
    pairs = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not key or not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        pairs[key] = value
    return pairs


def wait_ready(
    base: str, server: subprocess.Popen, timeout_s: float, workers: int = 1
) -> dict:
    """Block until every worker answers /health; loading takes a while.

    Workers become ready one at a time, so one answer does not mean all are up.
    """
    deadline = time.time() + timeout_s
    ready: set = set()
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("server exited during startup; see its log file")
        try:
            health = json.loads(http("GET", f"{base}/health"))
        except Exception:
            time.sleep(1)
            continue
        if health.get("cache", {}).get("status") != "ok" and workers > 1:
            raise RuntimeError("a worker has no Redis cache; see the server log")
        ready.add(health.get("pid"))
        if len(ready) >= workers:
            return health
        time.sleep(0.1)
    raise RuntimeError(f"only {len(ready)} of {workers} workers became ready in time")


def server_is_up(base: str) -> bool:
    try:
        http("GET", f"{base}/health", timeout=2)
        return True
    except Exception:
        return False


def stop_server(server: subprocess.Popen) -> None:
    """Stop the server and any worker processes it started."""
    if server.poll() is not None:
        return
    if os.name == "nt":
        # terminate() would leave multi-worker children running and holding the port.
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True
        )
    else:
        server.terminate()
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        server.kill()


def start_server(port: int, limit_concurrency: int, env: dict, log_path: Path):
    """Launch uvicorn from app/ with the given environment; returns (process, log file)."""
    log_file = open(log_path, "w")
    server = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "app:app",
            "--host", "0.0.0.0", "--port", str(port),
            "--no-access-log", "--limit-concurrency", str(limit_concurrency),
        ],
        cwd=ROOT / "app",
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return server, log_file


def require_free_port(base: str, port: int) -> None:
    """A leftover server would answer /health and silently run the test against
    the wrong configuration, so insist on a free port before starting."""
    deadline = time.time() + 15
    while server_is_up(base):
        if time.time() > deadline:
            raise RuntimeError(f"port {port} is still held by an earlier server")
        time.sleep(1)


def run_once(label: str, overrides: dict, args, out: Path) -> None:
    base = f"http://localhost:{args.port}"
    env = {**os.environ, **args.common_env, **overrides}
    require_free_port(base, args.port)
    server, log_file = start_server(
        args.port, args.limit_concurrency, env, out / f"server_{label}.log"
    )
    try:
        health = wait_ready(base, server, args.startup_timeout)
        if server.poll() is not None:
            raise RuntimeError("the server started by this run is not running")
        if health.get("cache", {}).get("status") != "ok":
            raise RuntimeError("Redis cache is not available; start Redis first")
        http("DELETE", f"{base}/cache")
        subprocess.run(
            [
                sys.executable, "-m", "locust",
                "-f", str(ROOT / "scripts" / "throughput.py"), args.user_class,
                "--host", base, "--headless",
                "-u", str(args.users), "-r", str(args.spawn_rate),
                "-t", f"{args.duration}s",
                "--csv", str(out / f"{args.prefix}_{label}"),
            ],
            cwd=ROOT,
            env=env,
        )
        final = json.loads(http("GET", f"{base}/health"))
        (out / f"health_{label}.json").write_text(json.dumps(final))
    finally:
        stop_server(server)
        log_file.close()


def read_run(label: str, args, out: Path) -> dict:
    with open(out / f"{args.prefix}_{label}_stats.csv", newline="") as f:
        agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
    health = json.loads((out / f"health_{label}.json").read_text())
    stages = health.get("stages", {})
    return {
        "label": label,
        "requests": int(agg["Request Count"]),
        "failures": int(agg["Failure Count"]),
        "median": float(agg["Median Response Time"]),
        "avg": float(agg["Average Response Time"]),
        "p95": float(agg["95%"]),
        "p99": float(agg["99%"]),
        "server_avg": stages.get("http.search", {}).get("avg_ms", float("nan")),
        "encodes": health.get("encoder", {}).get("items", 0),
    }


def print_summary(runs: list[dict], configs: dict[str, str]) -> None:
    header = f"{'run':<5}{'config':<34}{'reqs':>6}{'fail':>6}{'median':>8}{'avg':>7}{'p95':>6}{'p99':>6}{'srv avg':>9}{'encodes':>9}"
    print("\n" + header)
    for r in runs:
        config = configs[r["label"][0]]
        print(
            f"{r['label']:<5}{config:<34}{r['requests']:>6}{r['failures']:>6}"
            f"{r['median']:>8.0f}{r['avg']:>7.0f}{r['p95']:>6.0f}{r['p99']:>6.0f}"
            f"{r['server_avg']:>9.1f}{r['encodes']:>9}"
        )
    print("\nMedian of the repeats per configuration (ms):")
    for name, config in configs.items():
        group = [r for r in runs if r["label"][0] == name]
        if not group:
            continue
        print(
            f"  {name} [{config}]  median {statistics.median(r['median'] for r in group):.0f}"
            f"  avg {statistics.median(r['avg'] for r in group):.0f}"
            f"  p95 {statistics.median(r['p95'] for r in group):.0f}"
            f"  p99 {statistics.median(r['p99'] for r in group):.0f}"
            f"  (avg range {min(r['avg'] for r in group):.0f}-{max(r['avg'] for r in group):.0f})"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", nargs="+", required=True, help="KEY=VALUE overrides for configuration A")
    p.add_argument("--b", nargs="+", required=True, help="KEY=VALUE overrides for configuration B")
    p.add_argument("--env", nargs="*", default=[], help="KEY=VALUE applied to both configurations")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--users", type=int, default=20)
    p.add_argument("--spawn-rate", type=int, default=5)
    p.add_argument("--duration", type=int, default=100, help="seconds per run")
    p.add_argument("--user-class", default="ColdMissUser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--limit-concurrency", type=int, default=1024,
                   help="uvicorn connection cap; keep it above the user count")
    p.add_argument("--out", default="ab_results")
    p.add_argument("--prefix", default="run")
    p.add_argument("--startup-timeout", type=float, default=240.0)
    args = p.parse_args()

    args.common_env = parse_pairs(args.env)
    configs = {"A": " ".join(args.a), "B": " ".join(args.b)}
    overrides = {"A": parse_pairs(args.a), "B": parse_pairs(args.b)}

    base = f"http://localhost:{args.port}"
    if server_is_up(base):
        raise SystemExit(f"something already answers on port {args.port}; stop that server first")

    out = ROOT / args.out
    out.mkdir(exist_ok=True)

    order = []
    for i in range(args.repeats):
        names = ["A", "B"] if i % 2 == 0 else ["B", "A"]
        order += [(f"{n}{i + 1}", n) for n in names]

    runs = []
    for label, name in order:
        print(f"\n=== run {label}: {configs[name]} ===", flush=True)
        run_once(label, overrides[name], args, out)
        runs.append(read_run(label, args, out))

    print_summary(sorted(runs, key=lambda r: r["label"]), configs)
    print(f"\nFiles are in {out}")


if __name__ == "__main__":
    main()
