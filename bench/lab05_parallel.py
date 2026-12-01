"""Lab 5 M3: every (executor, workers) config, >= 3 fresh-process runs each, medians.

Usage: python bench/lab05_parallel.py data/pydocs --python python3 --out bench/results/lab05.json
       python bench/lab05_parallel.py data/pydocs --python python3.13t --executors serial threads
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("corpus")
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--executors", nargs="*", default=["serial", "threads", "processes"])
ap.add_argument("--workers", nargs="*", type=int, default=sorted({1, 2, 4, 8, os.cpu_count() or 1}))
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()

env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
rows = []
for executor in args.executors:
    for workers in [1] if executor == "serial" else args.workers:
        runs = []
        for _ in range(args.runs):
            res = subprocess.run(
                [args.python, str(HERE / "lab05_run.py"), args.corpus, executor, str(workers)],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            runs.append(json.loads(res.stdout.strip().splitlines()[-1]))
        row = {k: runs[0][k] for k in ("executor", "workers", "python", "gil", "docs")}
        for k in ("wall", "cpu", "rss_mib", "merge", "partial"):
            row[k] = statistics.median(r[k] for r in runs)
        row["walls"] = [round(r["wall"], 3) for r in runs]
        rows.append(row)
        print(
            f"{executor:>9} x{workers}: wall {row['wall']:.2f} s (runs {row['walls']}), cpu {row['cpu']:.2f} s, "
            f"rss {row['rss_mib']:.0f} MiB, merge {row['merge']:.2f} s",
            flush=True,
        )
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(rows, indent=1))
