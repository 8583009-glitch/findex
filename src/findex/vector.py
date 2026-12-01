"""Lab 8 M2: postings as NumPy arrays and vectorised BM25 / TF-IDF.

Layout (CSR-like, one flat array per field)::

    term_row["event"] = r
    doc_ids[offsets[r] : offsets[r + 1]]  -> int32 doc ids of the term, sorted
    tfs    [offsets[r] : offsets[r + 1]]  -> int32 term frequencies
    doc_len[doc_id]                       -> int32 tokens per document

A Python scorer makes ~10 attribute lookups, a method call and boxes floats *per posting*;
here each query term costs a handful of array expressions over all its postings at once
(``ufunc`` loops in C, contiguous memory). Top-k uses ``np.argpartition`` (O(n)) instead of a
full sort (O(n log n)).

The ranking is **identical** to Lab 3's ``ranking.ranked_ids`` (tested): same float64
operations in the same order, terms visited in the same order, ties broken by doc_id.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from findex.index import Index
from findex.query import And, Node, Not, Or, Phrase, Term, parse
from findex.ranking import BM25, Scorer, TfIdf

I32 = npt.NDArray[np.int32]
F64 = npt.NDArray[np.float64]


@dataclass(slots=True)
class NumpyIndex:
    term_row: dict[str, int]
    offsets: npt.NDArray[np.int64]
    doc_ids: I32
    tfs: I32
    doc_len: I32
    avg_doc_length: float

    @property
    def num_docs(self) -> int:
        return int(self.doc_len.shape[0])

    @classmethod
    def from_index(cls, index: Index) -> NumpyIndex:
        terms = list(index.postings)
        sizes = np.fromiter((len(index.postings[t]) for t in terms), np.int64, len(terms))
        offsets = np.zeros(len(terms) + 1, np.int64)
        np.cumsum(sizes, out=offsets[1:])
        n = int(offsets[-1])
        doc_ids = np.fromiter((p.doc_id for t in terms for p in index.postings[t]), np.int32, n)
        tfs = np.fromiter((p.tf for t in terms for p in index.postings[t]), np.int32, n)
        doc_len = np.zeros(index.num_docs, np.int32)
        for d, length in index.doc_lengths.items():
            doc_len[d] = length
        return cls({t: i for i, t in enumerate(terms)}, offsets, doc_ids, tfs, doc_len,
                   index.avg_doc_length)  # fmt: skip

    @classmethod
    def from_bin(cls, path: Path, *, mmap: bool = False) -> NumpyIndex:
        """Straight from the Lab 2 ``.bin`` file: ``np.frombuffer`` (or ``np.memmap``) over the
        array blocks — no Python object per posting is ever created."""
        from findex.store import read_bin_layout

        header, blocks = read_bin_layout(path)
        raw = np.memmap(path, np.uint8, mode="r") if mmap else np.fromfile(path, np.uint8)

        def block(name: str, dtype: type[np.generic]) -> npt.NDArray[np.generic]:
            start, count = blocks[name]
            return raw[start : start + count * np.dtype(dtype).itemsize].view(dtype)

        terms = header["terms"]
        doc_len = np.zeros(len(header["doc_lengths"]), np.int32)
        for d, length in header["doc_lengths"]:
            doc_len[d] = length
        avg = sum(n for _, n in header["doc_lengths"]) / len(doc_len) if len(doc_len) else 0.0
        return cls(
            {t: i for i, t in enumerate(terms)},
            block("term_offsets", np.uint64).astype(np.int64),
            block("doc_ids", np.uint32).view(np.int32),
            block("tfs", np.uint32).view(np.int32),
            doc_len,
            avg,
        )

    def postings(self, term: str) -> tuple[I32, I32]:
        row = self.term_row.get(term)
        if row is None:
            empty = np.empty(0, np.int32)
            return empty, empty
        lo, hi = int(self.offsets[row]), int(self.offsets[row + 1])
        return self.doc_ids[lo:hi], self.tfs[lo:hi]

    def df(self, term: str) -> int:
        row = self.term_row.get(term)
        return 0 if row is None else int(self.offsets[row + 1] - self.offsets[row])


# --------------------------------------------------------------------------- Boolean part
def evaluate(node: Node, nx: NumpyIndex, index: Index | None = None) -> I32:
    """Sorted unique doc ids matching ``node``, with NumPy set operations."""
    match node:
        case Term(text):
            return nx.postings(text)[0]
        case And(left, Not(child)):
            return np.setdiff1d(evaluate(left, nx, index), evaluate(child, nx, index), True)
        case And(Not(child), right):
            return np.setdiff1d(evaluate(right, nx, index), evaluate(child, nx, index), True)
        case And(left, right):
            return np.intersect1d(evaluate(left, nx, index), evaluate(right, nx, index), True)
        case Or(left, right):
            return np.union1d(evaluate(left, nx, index), evaluate(right, nx, index))
        case Not(child):
            all_ids = np.arange(nx.num_docs, dtype=np.int32)
            return np.setdiff1d(all_ids, evaluate(child, nx, index), True)
        case Phrase():
            if index is None:
                raise ValueError("phrase queries need the positional Index")
            return np.asarray(node.evaluate(index), dtype=np.int32)
        case _:
            raise TypeError(f"unknown node {node!r}")


# --------------------------------------------------------------------------- scoring
_LOG_TABLE: list[float] = [0.0]


def _log_tf(tf: I32) -> F64:
    """``math.log`` of integer tfs via a lookup table, so TF-IDF is bit-identical to Lab 3."""
    top = int(tf.max()) if tf.size else 0
    while len(_LOG_TABLE) <= top:
        _LOG_TABLE.append(math.log(len(_LOG_TABLE)))
    return np.asarray(_LOG_TABLE, np.float64)[tf]


def term_scores(scorer: Scorer, term: str, tf: I32, dl: I32, nx: NumpyIndex) -> F64:
    """Vectorised ``scorer.score`` for all postings of one term (same formula, same order)."""
    tf_f = tf.astype(np.float64)
    if isinstance(scorer, BM25):
        n, df = nx.num_docs, nx.df(term)
        idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        norm = 1.0 - scorer.b + scorer.b * dl.astype(np.float64) / nx.avg_doc_length
        return idf * tf_f * (scorer.k1 + 1.0) / (tf_f + scorer.k1 * norm)
    if isinstance(scorer, TfIdf):
        df = nx.df(term)
        if df == 0:
            return np.zeros(tf.shape, np.float64)
        return (1.0 + _log_tf(tf)) * math.log(nx.num_docs / df)
    raise TypeError(f"no vectorised version of {type(scorer).__name__}")


def ranked_ids_np(
    nx: NumpyIndex, query: str, scorer: Scorer, k: int, index: Index | None = None
) -> tuple[tuple[int, float], ...]:
    """NumPy twin of ``ranking.ranked_ids``: same results, same order."""
    tree = parse(query)
    matched = evaluate(tree, nx, index)
    if matched.size == 0:
        return ()
    mask = np.zeros(nx.num_docs, np.bool_)
    mask[matched] = True
    scores = np.zeros(nx.num_docs, np.float64)
    for term in set(tree.terms()):  # same iteration order as the Python scorer
        ids, tf = nx.postings(term)
        keep = mask[ids]
        ids, tf = ids[keep], tf[keep]
        scores[ids] += term_scores(scorer, term, tf, nx.doc_len[ids], nx)
    cand_scores = scores[matched]
    if k < matched.size:
        part = np.argpartition(-cand_scores, k - 1)[:k]
        # argpartition does not resolve ties at the k-th place; take every candidate tied with
        # the k-th score so the doc_id tie-break below is exact
        kth = cand_scores[part].min()
        part = np.flatnonzero(cand_scores >= kth)
    else:
        part = np.arange(matched.size)
    order = np.lexsort((matched[part], -cand_scores[part]))[:k]  # score desc, doc_id asc
    sel = part[order]
    return tuple(zip(matched[sel].tolist(), cand_scores[sel].tolist(), strict=True))
