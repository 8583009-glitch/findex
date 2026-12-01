"""Workload for py-spy / Scalene: load the index, then 30 uncached 3-term searches + snippets.

Usage: python bench/lab08_search_workload.py index.bin
"""

import sys
from pathlib import Path

from findex.corpus import read_document_text
from findex.query import parse
from findex.ranking import BM25, make_snippet, ranked_ids, search
from findex.store import load

index = load(Path(sys.argv[1]))
QUERIES = ["read OR csv OR file", "event OR loop OR coroutine", "sparse OR matrix OR graph"]
for i in range(30):
    q = QUERIES[i % 3]
    ranked_ids.cache_clear()
    terms = set(parse(q).terms())
    for r in search(index, q, BM25(), k=10):
        make_snippet(read_document_text(index.doc_meta[r.doc_id].path), terms)
