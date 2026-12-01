"""Boolean search over a saved index.

    python -m findex.search index.bin "query" [--engine merge|set] [--limit 10]

Query language (Lab 2, evaluated left to right; Lab 3 gives it a real parser):
``a b`` = a AND b, ``a OR b``, ``a NOT b`` (= a AND NOT b), ``NOT a`` at the start = all docs
except a. Every word goes through the same tokenizer as the corpus.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from findex.index import InvertedIndex
from findex.tokenize import tokenize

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
    from findex.store import load

    ap = argparse.ArgumentParser(prog="python -m findex.search", description="Boolean search")
    ap.add_argument("index", type=Path)
    ap.add_argument("query")
    ap.add_argument("--engine", choices=["merge", "set"], default="merge")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args(argv)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = load(args.index)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    hits = boolean_search(index, args.query, args.engine)
    t_search = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"{len(hits):,} documents match {args.query!r} (engine={args.engine})")
    for doc_id in hits[: args.limit]:
        print(f"  [{doc_id:>5}] {index.doc_meta[doc_id].title}")
    print(f"load {t_load:.2f} s | search {t_search * 1000:.2f} ms | peak {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
