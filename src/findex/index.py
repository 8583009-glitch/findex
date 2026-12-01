"""Inverted index: term -> postings sorted by doc_id.

    python -m findex.index data/pydocs --out index.bin [--positions] [--limit N]

Built in ONE pass over the lazy Lab 1 pipeline: for each document we count its tokens in a
small per-document Counter, then *flush* it into the global postings and forget the
document. Because documents arrive in increasing doc_id order, every postings list is
sorted by construction — no sort step needed.

Since Lab 3 the result is an ``Index`` object that behaves like a read-only mapping
``term -> list[Posting]`` (``len``, ``in``, ``[]``, iteration) — see ``collections.abc.Mapping``.
"""

from __future__ import annotations

import argparse
import logging
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

from findex.corpus import Document, iter_documents
from findex.models import DocMeta, Posting
from findex.tokenize import tokenize, tokens
from findex.utils import fmt_mib, peak_rss_bytes, timed

if TYPE_CHECKING:
    from findex.vector import NumpyIndex

log = logging.getLogger(__name__)


class Index(Mapping[str, list[Posting]]):
    """Read-only mapping ``term -> postings`` plus per-document data.

    ``Mapping`` gives us ``keys/items/values/get`` for free from the three abstract
    methods; ``__contains__`` is overridden only because a dict lookup is cheaper than the
    default try/except around ``__getitem__``.
    """

    def __init__(
        self,
        postings: dict[str, list[Posting]] | None = None,
        doc_lengths: dict[int, int] | None = None,
        doc_meta: dict[int, DocMeta] | None = None,
        positions: bool = False,
    ) -> None:
        self.postings: dict[str, list[Posting]] = postings if postings is not None else {}
        self.doc_lengths: dict[int, int] = doc_lengths if doc_lengths is not None else {}
        self.doc_meta: dict[int, DocMeta] = doc_meta if doc_meta is not None else {}
        self.positions = positions
        self.closed = False

    # --- the mapping protocol ------------------------------------------------------------
    def __getitem__(self, term: str) -> list[Posting]:
        return self.postings[term]  # KeyError if absent, as a Mapping must

    def __iter__(self) -> Iterator[str]:
        return iter(self.postings)

    def __len__(self) -> int:
        return len(self.postings)

    def __contains__(self, term: object) -> bool:
        return term in self.postings

    def __repr__(self) -> str:
        state = ", closed" if self.closed else ""
        return (
            f"Index(docs={self.num_docs:,}, terms={len(self):,}, positions={self.positions}{state})"
        )

    # Mapping defines __eq__ by content, which makes instances unhashable. An index is an
    # identity-bearing resource (two loads of the same file are two resources), so we use
    # identity equality/hash — this also lets an Index be a key of functools.lru_cache.
    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other

    # --- statistics -----------------------------------------------------------------------
    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)

    @cached_property
    def avg_doc_length(self) -> float:
        """Computed once on first access, then stored in the instance ``__dict__``."""
        return sum(self.doc_lengths.values()) / self.num_docs if self.num_docs else 0.0

    @cached_property
    def numpy(self) -> NumpyIndex:
        """Array copy of the postings for the vectorised scorer (Lab 8), built on first use."""
        from findex.vector import NumpyIndex

        return NumpyIndex.from_index(self)

    def doc_length(self, doc_id: int) -> int:
        return self.doc_lengths[doc_id]

    def df(self, term: str) -> int:
        """Document frequency: in how many documents the term occurs."""
        return len(self.postings.get(term, ()))

    def doc_ids(self, term: str) -> list[int]:
        return [p.doc_id for p in self.postings.get(term, ())]

    def all_doc_ids(self) -> list[int]:
        return sorted(self.doc_lengths)

    def close(self) -> None:
        """Drop the data (the "resource" of an in-memory index) and mark it closed."""
        self.postings = {}
        self.doc_lengths = {}
        self.doc_meta = {}
        self.__dict__.pop("avg_doc_length", None)
        self.__dict__.pop("numpy", None)
        self.closed = True


# Lab 2 name, kept so older scripts keep working.
InvertedIndex = Index


def _doc_terms(doc: Document, positions: bool) -> dict[str, list[int]] | Counter[str]:
    if positions:
        pos: defaultdict[str, list[int]] = defaultdict(list)
        for i, tok in enumerate(tokenize(doc.text)):
            pos[tok].append(i)
        return pos
    return Counter(tokens(doc.text))


PostingFactory = Callable[[int, int, tuple[int, ...]], Posting]


@timed
def build_index(
    docs: Iterable[Document],
    *,
    positions: bool = False,
    posting_factory: PostingFactory = Posting,
) -> Index:
    """Single streaming pass -> ``Index`` with ``list[Posting]`` postings.

    ``posting_factory`` exists for the Lab 2 memory study (``PlainPosting``).
    """
    postings: defaultdict[str, list[Posting]] = defaultdict(list)
    index = Index(positions=positions)
    for doc in docs:
        terms = _doc_terms(doc, positions)
        length = 0
        for term, value in terms.items():
            if isinstance(value, list):
                tf = len(value)
                postings[term].append(posting_factory(doc.doc_id, tf, tuple(value)))
            else:
                tf = value
                postings[term].append(posting_factory(doc.doc_id, tf, ()))
            length += tf
        index.doc_lengths[doc.doc_id] = length
        index.doc_meta[doc.doc_id] = DocMeta(doc.doc_id, doc.path, doc.title)
    index.postings = dict(postings)
    return index


@dataclass
class ArrayIndex:
    """Memory-study variant (Lab 2): no Posting objects at all, two ``array('I')`` per term."""

    postings: dict[str, tuple[array[int], array[int]]] = field(
        default_factory=dict[str, tuple[array[int], array[int]]]
    )
    doc_lengths: dict[int, int] = field(default_factory=dict[int, int])
    doc_meta: dict[int, DocMeta] = field(default_factory=dict[int, DocMeta])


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
    # pickled as `__main__.Index` and the file could not be loaded by anybody else.
    # Importing the module by its real name makes pickle record `findex.index.Index`.
    from findex import index as real
    from findex.store import save

    ap = argparse.ArgumentParser(prog="python -m findex.index", description="Build and save")
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--out", type=Path, required=True, help=".bin (array), .pkl or .json")
    ap.add_argument("--positions", action="store_true", help="store token positions")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true", help="log timings")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    t0 = time.perf_counter()
    index = real.build_index(
        islice(iter_documents(args.corpus), args.limit), positions=args.positions
    )
    t_build = time.perf_counter() - t0
    peak = peak_rss_bytes()

    t0 = time.perf_counter()
    save(index, args.out)
    t_save = time.perf_counter() - t0
    n_post = sum(len(p) for p in index.postings.values())
    print(
        f"indexed {index.num_docs:,} docs, {len(index):,} terms, {n_post:,} postings"
        f" | build {t_build:.2f} s, peak RSS {fmt_mib(peak)}"
        f" | saved {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB) in {t_save:.2f} s"
    )


if __name__ == "__main__":
    main()
