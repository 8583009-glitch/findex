"""Lab 8 M2: Lab 3 Python scorer vs NumPy scorer, BM25, k = 10, no cache. Median of 7 x N runs.

Usage: python bench/lab08_numpy.py index.bin
"""

import statistics
import sys
import time
import timeit
from pathlib import Path

from findex.query import parse
from findex.ranking import BM25, ranked_ids
from findex.store import load
from findex.vector import NumpyIndex, ranked_ids_np

path = Path(sys.argv[1])
index = load(path)
t0 = time.perf_counter()
nx = NumpyIndex.from_index(index)
t_from_index = time.perf_counter() - t0
py = ranked_ids.__wrapped__  # bypass lru_cache
bm25 = BM25()
QUERIES = [
    ("common term", "the"),
    ("rare term", "dijkstra"),
    ("3-term OR query", "read OR csv OR file"),
    ("3-term AND query", "parse command arguments"),
]
print("| Query | Docs matched | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |")
print("|---|---|---|---|---|")
for label, q in QUERIES:
    assert py(index, q, bm25, 10) == ranked_ids_np(nx, q, bm25, 10, index)
    matched = len(parse(q).evaluate(index))
    res = {}
    for name, fn in (
        ("py", lambda q=q: py(index, q, bm25, 10)),
        ("np", lambda q=q: ranked_ids_np(nx, q, bm25, 10, index)),
    ):
        n = 5 if name == "py" else 50
        res[name] = statistics.median(timeit.repeat(fn, number=n, repeat=7)) / n * 1000
    print(
        f"| {label}: `{q}` | {matched:,} | {res['py']:.2f} | {res['np']:.3f} | {res['py'] / res['np']:.1f}× |"
    )


# load times: Lab 2 objects vs NumPy straight from the .bin
def t(fn, n=5):
    return statistics.median(timeit.repeat(fn, number=1, repeat=n))


print()
print("| Load path | Time |")
print("|---|---|")
print(f"| Lab 2 `load()` -> 641k `Posting` objects | {t(lambda: load(path)) * 1000:.0f} ms |")
print(f"| `NumpyIndex.from_index()` (arrays from loaded objects) | {t_from_index * 1000:.0f} ms |")
print(
    f"| `NumpyIndex.from_bin()` (`np.fromfile` + views) | {t(lambda: NumpyIndex.from_bin(path)) * 1000:.1f} ms |"
)
print(
    f"| `NumpyIndex.from_bin(mmap=True)` (`np.memmap`) | {t(lambda: NumpyIndex.from_bin(path, mmap=True)) * 1000:.1f} ms |"
)
