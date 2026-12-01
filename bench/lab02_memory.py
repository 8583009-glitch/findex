"""Lab 2 M4: three postings representations on the same corpus.

Peak memory (build) is measured under tracemalloc; file size and load time use pickle of
the whole index object (load time = median of 3, without tracemalloc, which would slow it).

Usage: python bench/lab02_memory.py data/pydocs
"""

import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import cast

from findex.corpus import iter_documents
from findex.index import PostingFactory, build_array_index, build_index
from findex.models import PlainPosting, Posting
from findex.store import load_pickle, save_pickle

root = Path(sys.argv[1])
variants = {
    "`list[Posting]`, plain `@dataclass`": lambda: build_index(
        iter_documents(root), posting_factory=cast(PostingFactory, PlainPosting)
    ),
    "`list[Posting]`, `slots=True`": lambda: build_index(
        iter_documents(root), posting_factory=Posting
    ),
    "`array('I')` pairs, no objects": lambda: build_array_index(iter_documents(root)),
    "`slots=True` + positions": lambda: build_index(iter_documents(root), positions=True),
}
print("| Postings representation | Peak memory (build) | Index file size (pickle) | Load time |")
print("|---|---|---|---|")
tmp = Path(tempfile.mkdtemp())
for name, build in variants.items():
    tracemalloc.start()
    index = build()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    path = tmp / "ix.pkl"
    save_pickle(index, path)
    size = path.stat().st_size
    del index
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        obj = load_pickle(path)
        times.append(time.perf_counter() - t0)
        del obj
    print(
        f"| {name} | {peak / 2**20:.1f} MiB | {size / 2**20:.1f} MiB |"
        f" {statistics.median(times):.2f} s |"
    )
