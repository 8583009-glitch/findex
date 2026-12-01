"""Value objects of the index.

Both are ``frozen=True`` (immutable -> safe to hash, ``__hash__`` is generated from the
fields) and ``slots=True`` (no per-instance ``__dict__`` -> ~3x smaller, see README, Lab 2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Posting:
    """One (term, document) pair: how often the term occurs and, optionally, where.

    ``positions`` are *token* ordinals (0, 1, 2, ...) inside the document, used by phrase
    search. Empty when the index was built without ``--positions``.
    """

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DocMeta:
    """What we need to *show* a result without re-reading the corpus."""

    doc_id: int
    path: str
    title: str


# --- the two extra representations used only by the Lab 2 memory study -------------------


@dataclass(frozen=True)
class PlainPosting:
    """Same fields as ``Posting`` but without ``__slots__`` (every instance has a __dict__)."""

    doc_id: int
    tf: int
    positions: tuple[int, ...] = ()
