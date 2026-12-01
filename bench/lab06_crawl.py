"""Lab 6 M4: same seed, same max_pages, concurrency 1 / 5 / 20 against the local mirror.

For every row a fresh mirror (so its first-request faults repeat identically) and a fresh
`findex crawl` process (so peak RSS is per run). Mirror latency 100 ms +-30 %.

Usage: python bench/lab06_crawl.py data/pydocs [max_pages]
"""

import re
import subprocess
import sys
import time
from pathlib import Path

root = sys.argv[1]
max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 300
findex = str(Path(sys.executable).parent / "findex")
here = Path(__file__).parent
rows = [(1, 1), (5, 5), (20, 20), (20, 2)]  # (concurrency, per-host)
print("| Concurrency | Per-host | Pages | Wall (s) | Pages/s | Errors | Retries | Peak RSS |")
print("|---|---|---|---|---|---|---|---|")
for conc, per_host in rows:
    mirror = subprocess.Popen(
        [
            sys.executable,
            str(here.parent / "scripts/mirror_site.py"),
            root,
            "--port",
            "8766",
            "--latency",
            "0.1",
            "--stall",
            "4",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert mirror.stdout is not None
    mirror.stdout.readline()  # wait until it listens
    log = Path(f"/tmp/crawl_c{conc}_h{per_host}.log")
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            findex,
            "crawl",
            "http://127.0.0.1:8766/",
            "--max-pages",
            str(max_pages),
            "--concurrency",
            str(conc),
            "--per-host",
            str(per_host),
            "--timeout",
            "3",
            "--out",
            f"/tmp/crawl_c{conc}.jsonl",
            "--log",
            str(log),
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"COLUMNS": "200", "PATH": ""},
    )
    wall = time.perf_counter() - t0
    mirror.terminate()
    mirror.wait()
    out = " ".join(res.stdout.split())
    m = re.search(
        r"crawled (\d+) pages in ([\d.]+) s \(([\d.]+) pages/s\), (\d+) errors.*peak RSS ([\d.]+ MiB)",
        out,
    )
    assert m, out
    retries = log.read_text().count(" retry ")
    print(
        f"| {conc} | {per_host} | {m[1]} | {float(m[2]):.1f} | {float(m[3]):.1f} | {m[4]} | {retries} | {m[5]} |",
        flush=True,
    )
