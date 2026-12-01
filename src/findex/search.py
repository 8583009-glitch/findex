"""Boolean search over a saved index.

    python -m findex.search index.bin "query" [--engine merge|set] [--limit 10]

Query language (Lab 2, evaluated left to right; Lab 3 gives it a real parser):
``a b`` = a AND b, ``a OR b``, ``a NOT b`` (= a AND NOT b), ``NOT a`` at the start = all docs
except a. Every word goes through the same tokenizer as the corpus.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from findex.index import InvertedIndex
from findex.tokenize import tokenize
from findex.utils import fmt_mib, peak_rss_bytes

Engine = Literal["merge", "set"]


# ------------------------------------------------------------- two-pointer merges, O(n + m)
def intersect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            i += 1
        else:
            j += 1
    return out


def union(a: Sequence[int], b: Sequence[int]) -> list[int]:
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x == y:
            out.append(x)
            i += 1
            j += 1
        elif x < y:
            out.append(x)
            i += 1
        else:
            out.append(y)
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def difference(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Elements of ``a`` that are not in ``b`` (AND NOT)."""
    i = j = 0
    out: list[int] = []
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


# ------------------------------------------------------------- set-based alternative
def set_intersect(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) & set(b))


def set_union(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) | set(b))


def set_difference(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return sorted(set(a) - set(b))


OPS = {
    "merge": {"AND": intersect, "OR": union, "NOT": difference},
    "set": {"AND": set_intersect, "OR": set_union, "NOT": set_difference},
}


def doc_ids(index: InvertedIndex, word: str) -> list[int]:
    """Docs containing every token of ``word`` (``read_csv`` -> read AND csv)."""
    result: list[int] | None = None
    for tok in tokenize(word):
        ids = [p.doc_id for p in index.postings.get(tok, ())]
        result = ids if result is None else intersect(result, ids)
    return result or []


def boolean_search(index: InvertedIndex, query: str, engine: Engine = "merge") -> list[int]:
    ops = OPS[engine]
    words = query.split()
    result: list[int] | None = None
    op = "AND"
    for w in words:
        if w in ("AND", "OR", "NOT"):
            op = w
            continue
        ids = doc_ids(index, w)
        if result is None:
            result = difference(sorted(index.doc_lengths), ids) if op == "NOT" else ids
        else:
            result = ops[op](result, ids)
        op = "AND"
    return result or []


def main(argv: list[str] | None = None) -> None:
    from findex.query import QuerySyntaxError
    from findex.ranking import (
        SCORERS,
        SearchResult,
        count_matches,
        make_snippet,
        read_document_text,
        search,
    )
    from findex.store import open_index

    ap = argparse.ArgumentParser(prog="python -m findex.search", description="Search an index")
    ap.add_argument("index", type=Path)
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=10, help="number of ranked results")
    ap.add_argument("--scorer", choices=sorted(SCORERS), default="bm25")
    ap.add_argument("--boolean", action="store_true", help="Lab 2 mode: unranked doc_ids")
    ap.add_argument("--engine", choices=["merge", "set"], default="merge", help="--boolean only")
    ap.add_argument("--repeat", type=int, default=1, help="run the query N times (cache demo)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log timings and cache hits")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s: %(message)s",
    )

    t0 = time.perf_counter()
    with open_index(args.index) as index:
        t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        if args.boolean:
            hits = boolean_search(index, args.query, args.engine)
            t_search = time.perf_counter() - t0
            print(f"{len(hits):,} documents match {args.query!r} (engine={args.engine})")
            for doc_id in hits[: args.k]:
                print(f"  [{doc_id:>5}] {index.doc_meta[doc_id].title}")
        else:
            results: list[SearchResult] = []
            try:
                for _ in range(args.repeat):
                    results = search(index, args.query, SCORERS[args.scorer], args.k)
                total = count_matches(index, args.query)
            except QuerySyntaxError as exc:
                raise SystemExit(f"error: bad query: {exc}") from None
            t_search = time.perf_counter() - t0
            from findex.query import parse

            terms = set(parse(args.query).terms())
            print(f"{total:,} documents match {args.query!r}; top {len(results)} by {args.scorer}:")
            for rank, r in enumerate(results, 1):
                text = read_document_text(index.doc_meta[r.doc_id].path)
                snip = make_snippet(text, terms).highlight("\033[1;33m", "\033[0m")
                print(f"{rank:>2}. {r.score:6.2f}  {r.title}")
                print(f"      {snip}")
    peak = peak_rss_bytes()
    print(f"load {t_load:.2f} s | search {t_search * 1000:.2f} ms | peak RSS {fmt_mib(peak)}")


if __name__ == "__main__":
    main()
