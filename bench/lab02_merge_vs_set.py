"""Lab 2 M2: two-pointer merge vs set operations.

Pairs: the two most common terms (by df), the two rarest terms that still co-occur in a
document (df = 2), and a mixed common+rare pair. Median of 7 x timeit(number=20).

Usage: python bench/lab02_merge_vs_set.py index.bin
"""

import statistics
import sys
import timeit
from pathlib import Path

from findex.search import OPS
from findex.store import load

index = load(Path(sys.argv[1]))
ids = {t: [p.doc_id for p in pl] for t, pl in index.postings.items()}
by_df = sorted(ids, key=lambda t: len(ids[t]), reverse=True)
common = by_df[:2]
rare = next(
    [a, b]
    for a in reversed(by_df)
    if len(ids[a]) == 2
    for b in reversed(by_df)
    if b != a and len(ids[b]) == 2 and ids[a] == ids[b] and a.isalpha() and b.isalpha()
)
mixed = [common[0], rare[0]]

print("| Pair | df | Op | merge (µs) | set (µs) | faster |")
print("|---|---|---|---|---|---|")
for label, (a, b) in (("2 most common", common), ("2 rarest", rare), ("common + rare", mixed)):
    for op in ("AND", "OR"):
        res = {}
        for engine in ("merge", "set"):
            fn = OPS[engine][op]
            runs = timeit.repeat(lambda: fn(ids[a], ids[b]), number=20, repeat=7)  # noqa: B023
            res[engine] = statistics.median(runs) / 20 * 1e6
        assert OPS["merge"][op](ids[a], ids[b]) == OPS["set"][op](ids[a], ids[b])
        win = "merge" if res["merge"] < res["set"] else "set"
        ratio = max(res.values()) / min(res.values())
        print(
            f"| {label}: `{a}`, `{b}` | {len(ids[a])}, {len(ids[b])} | {op} |"
            f" {res['merge']:.1f} | {res['set']:.1f} | {win} ×{ratio:.1f} |"
        )
