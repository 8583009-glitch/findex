"""Lab 2 M3: save/load time and file size per format (median of 3, no tracemalloc).

Usage: python bench/lab02_store.py data/pydocs
"""

import statistics
import sys
import tempfile
import time
from pathlib import Path

from findex.corpus import iter_documents
from findex.index import build_index
from findex.store import load, save

root = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp())
print("| Format | Positions | File size | Save (s) | Load (s) |")
print("|---|---|---|---|---|")
for positions in (False, True):
    index = build_index(iter_documents(root), positions=positions)
    for ext in (".pkl", ".json", ".bin"):
        path = tmp / f"ix{ext}"
        saves, loads = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            save(index, path)
            saves.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            back = load(path)
            loads.append(time.perf_counter() - t0)
            assert back.postings == index.postings and back.doc_meta == index.doc_meta
            del back
        print(
            f"| `{ext}` | {'yes' if positions else 'no'} | {path.stat().st_size / 2**20:.1f} MiB |"
            f" {statistics.median(saves):.2f} | {statistics.median(loads):.2f} |"
        )
