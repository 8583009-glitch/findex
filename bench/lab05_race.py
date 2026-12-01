"""Lab 5 M4: the race that free-threading exposes.

A *tempting* threaded indexer: every thread tokenizes its share of documents and adds
counts to ONE shared Counter (``counts[tok] += 1``). That is a read-modify-write:
LOAD counts[tok] -> +1 -> STORE. Two threads can both read 41 and both store 42.

Variants: shared Counter without a lock (bug), with a Lock (fix 1), per-thread Counters
merged at the end (fix 2 = what build_partial/merge does).

Usage: python bench/lab05_race.py data/pydocs [threads]
"""

import sys
import threading
import time
from collections import Counter
from pathlib import Path

from findex.corpus import list_paths, read_text
from findex.tokenize import tokenize

root = Path(sys.argv[1])
n_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
texts = [read_text(p) for p in list_paths(root)[:1500]]
chunks = [texts[i::n_threads] for i in range(n_threads)]
expected = Counter(t for text in texts for t in tokenize(text))


def run(worker, shared):  # type: ignore[no-untyped-def]
    threads = [threading.Thread(target=worker, args=(c, shared)) for c in chunks]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


def unsafe(chunk, counts):  # type: ignore[no-untyped-def]
    for text in chunk:
        for tok in tokenize(text):
            counts[tok] += 1  # not atomic


lock = threading.Lock()


def locked(chunk, counts):  # type: ignore[no-untyped-def]
    for text in chunk:
        for tok in tokenize(text):
            with lock:
                counts[tok] += 1


def private(chunk, out):  # type: ignore[no-untyped-def]
    local = Counter(t for text in chunk for t in tokenize(text))
    with lock:  # one short critical section per thread
        out.append(local)


gil = getattr(sys, "_is_gil_enabled", lambda: True)()
print(
    f"Python {sys.version.split()[0]}, GIL enabled: {gil}, threads: {n_threads}, tokens: {expected.total():,}"
)
for name, worker in (("shared Counter, no lock", unsafe), ("shared Counter + Lock", locked)):
    for attempt in range(3):
        counts: Counter[str] = Counter()
        wall = run(worker, counts)
        lost = expected.total() - counts.total()
        wrong = sum(1 for k in expected if counts[k] != expected[k])
        print(
            f"  {name:<26} run {attempt + 1}: {wall:5.2f} s, lost updates {lost:>8,}, wrong terms {wrong:>6,}"
        )
parts: list[Counter[str]] = []
wall = run(private, parts)
merged = sum(parts, Counter())
print(
    f"  {'per-thread Counter + merge':<26}      : {wall:5.2f} s, lost updates {expected.total() - merged.total():>8,}, wrong terms {sum(1 for k in expected if merged[k] != expected[k]):>6,}"
)
