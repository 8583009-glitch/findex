"""Inverted index: term -> postings sorted by doc_id.

    python -m findex.index data/pydocs --out index.bin [--positions] [--limit N]

Built in ONE pass over the lazy Lab 1 pipeline: for each document we count its tokens in a
small per-document Counter, then *flush* it into the global postings and forget the
document. Because documents arrive in increasing doc_id order, every postings list is
sorted by construction — no sort step needed.
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from findex.corpus import Document, iter_documents
from findex.models import DocMeta, PlainPosting, Posting
from findex.tokenize import tokenize


@dataclass
class InvertedIndex:
    postings: dict[str, list[Posting]] = field(default_factory=dict)
    doc_lengths: dict[int, int] = field(default_factory=dict)
    doc_meta: dict[int, DocMeta] = field(default_factory=dict)
    positions: bool = False

    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)


def _doc_terms(doc: Document, positions: bool) -> dict[str, list[int]] | Counter[str]:
    if positions:
        pos: defaultdict[str, list[int]] = defaultdict(list)
        for i, tok in enumerate(tokenize(doc.text)):
            pos[tok].append(i)
        return pos
    return Counter(tokenize(doc.text))


def build_index(
    docs: Iterable[Document],
    *,
    positions: bool = False,
    posting_cls: type[Posting] | type[PlainPosting] = Posting,
) -> InvertedIndex:
    """Single streaming pass -> ``InvertedIndex`` with ``list[Posting]`` postings."""
    postings: defaultdict[str, list[Posting]] = defaultdict(list)
    index = InvertedIndex(positions=positions)
    for doc in docs:
        terms = _doc_terms(doc, positions)
        length = 0
        for term, value in terms.items():
            if positions:
                assert isinstance(value, list)
                tf = len(value)
                postings[term].append(posting_cls(doc.doc_id, tf, tuple(value)))  # type: ignore[arg-type]
            else:
                assert isinstance(value, int)
                tf = value
                postings[term].append(posting_cls(doc.doc_id, tf))  # type: ignore[arg-type]
            length += tf
        index.doc_lengths[doc.doc_id] = length
        index.doc_meta[doc.doc_id] = DocMeta(doc.doc_id, doc.path, doc.title)
    index.postings = dict(postings)
    return index


@dataclass
class ArrayIndex:
    """Memory-study variant: no Posting objects at all, two ``array('I')`` per term."""

    postings: dict[str, tuple[array[int], array[int]]] = field(default_factory=dict)
    doc_lengths: dict[int, int] = field(default_factory=dict)
    doc_meta: dict[int, DocMeta] = field(default_factory=dict)


def build_array_index(docs: Iterable[Document]) -> ArrayIndex:
    postings: defaultdict[str, tuple[array[int], array[int]]] = defaultdict(
        lambda: (array("I"), array("I"))
    )
    index = ArrayIndex()
    for doc in docs:
        counts = Counter(tokenize(doc.text))
        for term, tf in counts.items():
            ids, tfs = postings[term]
            ids.append(doc.doc_id)
            tfs.append(tf)
        index.doc_lengths[doc.doc_id] = counts.total()
        index.doc_meta[doc.doc_id] = DocMeta(doc.doc_id, doc.path, doc.title)
    index.postings = dict(postings)
    return index


def main(argv: list[str] | None = None) -> None:
    # Under `python -m findex.index` this module is `__main__`; classes defined here would be
    # pickled as `__main__.InvertedIndex` and the file could not be loaded by anybody else.
    # Importing the module by its real name makes pickle record `findex.index.InvertedIndex`.
    from findex import index as real
    from findex.store import save

    ap = argparse.ArgumentParser(prog="python -m findex.index", description="Build and save")
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--out", type=Path, required=True, help=".bin (array), .pkl or .json")
    ap.add_argument("--positions", action="store_true", help="store token positions")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = real.build_index(
        islice(iter_documents(args.corpus), args.limit), positions=args.positions
    )
    t_build = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t0 = time.perf_counter()
    save(index, args.out)
    t_save = time.perf_counter() - t0
    n_post = sum(len(p) for p in index.postings.values())
    print(
        f"indexed {index.num_docs:,} docs, {len(index.postings):,} terms, {n_post:,} postings"
        f" | build {t_build:.2f} s, peak {peak / 2**20:.1f} MiB"
        f" | saved {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB) in {t_save:.2f} s"
    )


if __name__ == "__main__":
    main()
