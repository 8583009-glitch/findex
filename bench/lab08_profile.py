"""Lab 8 M1: cProfile of index build and of a 3-term search (load + search + snippets).

Usage: python bench/lab08_profile.py data/pydocs index.bin   (writes bench/results/*.prof)
"""

import cProfile
import pstats
import sys
from pathlib import Path

from findex.corpus import list_paths, read_document_text
from findex.parallel import build_parallel
from findex.query import parse
from findex.ranking import BM25, make_snippet, ranked_ids, search
from findex.store import load

corpus, index_path = Path(sys.argv[1]), Path(sys.argv[2])
out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
QUERY = "read OR csv OR file"


def build() -> None:
    build_parallel(list_paths(corpus), executor="serial")


def query() -> None:
    index = load(index_path)
    for _ in range(5):
        ranked_ids.cache_clear()
        results = search(index, QUERY, BM25(), k=10)
        terms = set(parse(QUERY).terms())
        for r in results:
            make_snippet(read_document_text(index.doc_meta[r.doc_id].path), terms)


for name, fn in (("index", build), ("search", query)):
    prof = cProfile.Profile()
    prof.runcall(fn)
    prof.dump_stats(out / f"lab08_{name}.prof")
    print(f"\n===== {name}: top 12 by tottime")
    pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(12)
