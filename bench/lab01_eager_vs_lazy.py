"""Lab 1 M4: eager vs lazy, 3 runs each, median.

Usage: python bench/lab01_eager_vs_lazy.py data/pydocs
"""

import statistics
import sys
from pathlib import Path

from findex.stats import eager_stats, lazy_stats, measure

root = Path(sys.argv[1])
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
print("| Version | Documents | Tokens | Peak memory (tracemalloc) | Elapsed (median of 3) |")
print("|---|---|---|---|---|")
for name, fn in (("eager (lists)", eager_stats), ("lazy (generators)", lazy_stats)):
    runs = [measure(fn, root, limit) for _ in range(3)]
    st = runs[0][0]
    el = statistics.median(r[1] for r in runs)
    pk = statistics.median(r[2] for r in runs)
    print(f"| {name} | {st.documents:,} | {st.tokens:,} | {pk / 2**20:.1f} MiB | {el:.2f} s |")
