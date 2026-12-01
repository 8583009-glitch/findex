"""Lab 7 M4: oha load test of /search — 1 worker async def, 1 worker def, 4 workers def.

Queries: 20 x 20 two-word AND queries x 3 pages = 1 200 distinct URLs (> the 256-entry
lru_cache, so most requests are real searches). 50 connections, 20 s per row.

Usage: python bench/lab07_load.py /tmp/web.bin [path/to/oha]
       python bench/lab07_load.py --remote https://findex.onrender.com   # the deployed service
"""

import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

WORDS = [
    "read",
    "file",
    "data",
    "array",
    "graph",
    "event",
    "loop",
    "http",
    "json",
    "sparse",
    "matrix",
    "parse",
    "thread",
    "lock",
    "time",
    "path",
    "string",
    "list",
    "test",
    "plot",
]
FINDEX = str(Path(sys.executable).parent / "findex")
OHA = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[1].startswith("--") else "oha"
NOPROXY = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}


def url_file(base: str) -> str:
    urls = [
        f"{base}/search?q={a}%20{b}&page={p}"
        for a, b in itertools.product(WORDS, WORDS)
        for p in (1, 2, 3)
    ]
    random.Random(7).shuffle(urls)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(urls) + "\n")
    return f.name


def oha(base: str, conc: int, seconds: int) -> dict:
    out = subprocess.run(
        [
            OHA,
            "-c",
            str(conc),
            "-z",
            f"{seconds}s",
            "--no-tui",
            "--output-format",
            "json",
            "--urls-from-file",
            url_file(base),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=NOPROXY,
    ).stdout
    data = json.loads(out)
    pct = data["latencyPercentiles"]
    codes = data.get("statusCodeDistribution", {})
    return {
        "rps": data["summary"]["requestsPerSec"],
        "p50": pct["p50"] * 1000,
        "p95": pct["p95"] * 1000,
        "p99": pct["p99"] * 1000,
        "ok": data["summary"]["successRate"],
        "codes": codes,
    }


def row(label: str, r: dict, conc: int) -> None:
    print(
        f"| {label} | `/search` | {conc} | {r['rps']:.1f} | {r['p50']:.0f} | {r['p95']:.0f} |"
        f" {r['p99']:.0f} | {r['codes']} |",
        flush=True,
    )


print("| Target | Route | Concurrency | RPS | p50 (ms) | p95 | p99 | status codes |")
print("|---|---|---|---|---|---|---|---|")
if sys.argv[1] == "--remote":
    row("deployed", oha(sys.argv[2].rstrip("/"), 20, 20), 20)
    sys.exit()
for label, workers, async_search in (
    ("local, 1 worker, `async def`", 1, True),
    ("local, 1 worker, `def`", 1, False),
    ("local, 2 workers, `def`", 2, False),
    ("local, 4 workers, `def`", 4, False),
):
    env = {**NOPROXY, "INDEX_PATH": sys.argv[1], "ASYNC_SEARCH": str(async_search).lower()}
    srv = subprocess.Popen(
        [FINDEX, "serve", "--port", "8013", "--workers", str(workers)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                if httpx.get("http://127.0.0.1:8013/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.3)
        time.sleep(2 if workers > 1 else 0)  # let every worker finish loading the index
        row(label, oha("http://127.0.0.1:8013", 50, 20), 50)
    finally:
        srv.terminate()
        srv.wait()
