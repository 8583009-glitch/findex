"""Corpus statistics in one streaming pass.

    python -m findex.stats data/pydocs [--limit N] [--eager] [--top 50]

The lazy pipeline is::

    docs   = islice(iter_documents(root), limit)          # generator
    tokens = (tok for doc in docs for tok in tokenize(...)) # generator
    counts = Counter(...)                                   # the only thing that grows

``--eager`` runs the deliberately bad version (lists everywhere) for the comparison table.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from findex.corpus import iter_documents
from findex.tokenize import tokenize


@dataclass
class CorpusStats:
    documents: int
    tokens: int
    vocabulary: int
    top: list[tuple[str, int]]


def lazy_stats(root: Path, limit: int | None = None, top: int = 50) -> CorpusStats:
    """One pass, constant memory apart from the Counter."""
    counts: Counter[str] = Counter()
    n_docs = 0
    for doc in islice(iter_documents(root), limit):
        n_docs += 1
        counts.update(tokenize(doc.text))
    return CorpusStats(n_docs, counts.total(), len(counts), counts.most_common(top))


def eager_stats(root: Path, limit: int | None = None, top: int = 50) -> CorpusStats:
    """The 'greedy' version: every stage materialises a full list before the next starts."""
    docs = list(iter_documents(root))  # all texts in RAM
    if limit is not None:
        docs = docs[:limit]
    tokenized = [list(tokenize(d.text)) for d in docs]  # list of lists of str
    all_tokens = [tok for toks in tokenized for tok in toks]  # one more flat list
    counts = Counter(all_tokens)
    return CorpusStats(len(docs), len(all_tokens), len(counts), counts.most_common(top))


def measure[**P, R](fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> tuple[R, float, int]:
    """Run ``fn`` once under tracemalloc -> (result, elapsed seconds, peak bytes)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m findex.stats", description="Corpus statistics")
    ap.add_argument("root", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents")
    ap.add_argument("--eager", action="store_true", help="run the list-based version instead")
    ap.add_argument("--top", type=int, default=50)
    args = ap.parse_args(argv)

    fn = eager_stats if args.eager else lazy_stats
    stats, elapsed, peak = measure(fn, args.root, args.limit, args.top)

    print(f"version     : {'eager (lists)' if args.eager else 'lazy (generators)'}")
    print(f"documents   : {stats.documents:,}")
    print(f"tokens      : {stats.tokens:,}")
    print(f"vocabulary  : {stats.vocabulary:,}")
    print(f"elapsed     : {elapsed:.2f} s")
    print(f"peak memory : {peak / 2**20:.1f} MiB (tracemalloc)")
    print(f"top-{args.top} terms:")
    for rank, (term, n) in enumerate(stats.top, 1):
        print(f"  {rank:>3}. {term:<20} {n:,}")


if __name__ == "__main__":
    main()
