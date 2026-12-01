"""Persisting the index: three formats, chosen by file extension.

* ``.pkl``  — ``pickle``. Simplest and fast, but see the warning in ``load_pickle``.
* ``.json`` — text, portable, safe to load, but big and slow.
* ``.bin``  — my binary format: a small JSON header + a few flat ``array('I')`` blocks.
  Safe to load (only numbers and strings are read, no code), compact, and the arrays load
  with one ``frombytes`` each.

Binary layout (all integers little-endian)::

    b"FIDX1\\n"
    u64 header_len, header (UTF-8 JSON: terms, doc_meta, doc_lengths, positions flag)
    block term_offsets  array('Q')  len = n_terms + 1   (posting index where a term starts)
    block doc_ids       array('I')  len = n_postings
    block tfs           array('I')  len = n_postings
    [block pos_offsets  array('Q')  len = n_postings + 1   only with positions]
    [block positions    array('I')  len = sum(tf)          only with positions]

    block = u64 item_count, raw bytes
"""

from __future__ import annotations

import json
import logging
import pickle
import struct
import sys
from array import array
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, TypedDict, cast

from findex.index import ArrayIndex, InvertedIndex
from findex.models import DocMeta, Posting
from findex.utils import no_gc, timed

log = logging.getLogger(__name__)

MAGIC = b"FIDX1\n"


class BinHeader(TypedDict):
    """Shape of the JSON header of a ``.bin`` index (json.loads returns Any; we cast once)."""

    positions: bool
    terms: list[str]
    doc_meta: list[tuple[int, str, str]]
    doc_lengths: list[tuple[int, int]]


# ---------------------------------------------------------------- pickle
def save_pickle(obj: object, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> object:
    with no_gc():
        return _load_pickle(path)


def _load_pickle(path: Path) -> object:
    # SECURITY: never call pickle.load on a file you did not create yourself.
    # A pickle is not data, it is a small program for the unpickling VM: the REDUCE opcode
    # calls any importable callable with any arguments (e.g. os.system("rm -rf ~")),
    # and a class can define __reduce__ to make that happen. Loading a downloaded
    # index.pkl == running a downloaded script. Use .json or .bin for untrusted input.
    with path.open("rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- json
def save_json(index: InvertedIndex, path: Path) -> None:
    data = {
        "positions": index.positions,
        "doc_lengths": index.doc_lengths,
        "doc_meta": [[m.doc_id, m.path, m.title] for m in index.doc_meta.values()],
        "postings": {
            term: [[p.doc_id, p.tf, list(p.positions)] if index.positions else [p.doc_id, p.tf]
                   for p in plist]
            for term, plist in index.postings.items()
        },
    }  # fmt: skip
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def load_json(path: Path) -> InvertedIndex:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    positions: bool = data["positions"]
    postings = {
        term: [Posting(p[0], p[1], tuple(p[2]) if positions else ()) for p in plist]
        for term, plist in data["postings"].items()
    }
    return InvertedIndex(
        postings=postings,
        doc_lengths={int(k): v for k, v in data["doc_lengths"].items()},
        doc_meta={m[0]: DocMeta(m[0], m[1], m[2]) for m in data["doc_meta"]},
        positions=positions,
    )


# ---------------------------------------------------------------- binary (array)
def _write_block(f: BinaryIO, arr: array[int]) -> None:
    if sys.byteorder == "big":
        arr = array(arr.typecode, arr)
        arr.byteswap()
    f.write(struct.pack("<Q", len(arr)))
    arr.tofile(f)


def _read_block(f: BinaryIO, typecode: str) -> array[int]:
    (n,) = struct.unpack("<Q", f.read(8))
    arr: array[int] = array(typecode)
    arr.frombytes(f.read(n * arr.itemsize))
    if sys.byteorder == "big":
        arr.byteswap()
    return arr


def save_bin(index: InvertedIndex, path: Path) -> None:
    terms = list(index.postings)
    term_offsets, doc_ids, tfs = array("Q", [0]), array("I"), array("I")
    pos_offsets, positions = array("Q", [0]), array("I")
    for term in terms:
        for p in index.postings[term]:
            doc_ids.append(p.doc_id)
            tfs.append(p.tf)
            if index.positions:
                positions.extend(p.positions)
                pos_offsets.append(len(positions))
        term_offsets.append(len(doc_ids))
    header = json.dumps(
        {
            "positions": index.positions,
            "terms": terms,
            "doc_meta": [[m.doc_id, m.path, m.title] for m in index.doc_meta.values()],
            "doc_lengths": [[d, n] for d, n in index.doc_lengths.items()],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for block in (term_offsets, doc_ids, tfs):
            _write_block(f, block)
        if index.positions:
            _write_block(f, pos_offsets)
            _write_block(f, positions)


def _read_bin(path: Path) -> tuple[BinHeader, list[array[int]]]:
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a findex binary index")
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = cast(BinHeader, json.loads(f.read(hlen)))
        blocks = [_read_block(f, tc) for tc in ("Q", "I", "I")]
        if header["positions"]:
            blocks += [_read_block(f, "Q"), _read_block(f, "I")]
    return header, blocks


def read_bin_layout(path: Path) -> tuple[BinHeader, dict[str, tuple[int, int]]]:
    """Header + ``{block: (byte offset of the data, item count)}`` without reading the arrays,
    so NumPy can map them directly (``np.frombuffer`` / ``np.memmap``)."""
    names = ["term_offsets", "doc_ids", "tfs", "pos_offsets", "positions"]
    sizes = {"term_offsets": 8, "doc_ids": 4, "tfs": 4, "pos_offsets": 8, "positions": 4}
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a findex binary index")
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = cast(BinHeader, json.loads(f.read(hlen)))
        layout: dict[str, tuple[int, int]] = {}
        for name in names[: 5 if header["positions"] else 3]:
            (count,) = struct.unpack("<Q", f.read(8))
            layout[name] = (f.tell(), count)
            f.seek(count * sizes[name], 1)
    return header, layout


def load_bin(path: Path) -> InvertedIndex:
    header, blocks = _read_bin(path)
    term_offsets, doc_ids, tfs = blocks[:3]
    has_pos = bool(header["positions"])
    pos_offsets, pos = (blocks[3], blocks[4]) if has_pos else (array("Q"), array("I"))
    postings: dict[str, list[Posting]] = {}
    terms = header["terms"]
    for t, term in enumerate(terms):
        lo, hi = term_offsets[t], term_offsets[t + 1]
        if has_pos:
            postings[term] = [
                Posting(doc_ids[i], tfs[i], tuple(pos[pos_offsets[i] : pos_offsets[i + 1]]))
                for i in range(lo, hi)
            ]
        else:
            postings[term] = [Posting(doc_ids[i], tfs[i]) for i in range(lo, hi)]
    return InvertedIndex(
        postings=postings,
        doc_lengths=dict(header["doc_lengths"]),
        doc_meta={m[0]: DocMeta(*m) for m in header["doc_meta"]},
        positions=has_pos,
    )


def load_bin_arrays(path: Path) -> ArrayIndex:
    """Load the binary index *without* creating Posting objects (Lab 2 memory study)."""
    header, blocks = _read_bin(path)
    term_offsets, doc_ids, tfs = blocks[:3]
    terms = header["terms"]
    postings: dict[str, tuple[array[int], array[int]]] = {}
    for t, term in enumerate(terms):
        lo, hi = term_offsets[t], term_offsets[t + 1]
        postings[term] = (doc_ids[lo:hi], tfs[lo:hi])
    return ArrayIndex(
        postings=postings,
        doc_lengths=dict(header["doc_lengths"]),
        doc_meta={m[0]: DocMeta(*m) for m in header["doc_meta"]},
    )


# ---------------------------------------------------------------- dispatch by extension
@timed
def save(index: InvertedIndex, path: Path) -> None:
    match path.suffix:
        case ".pkl" | ".pickle":
            save_pickle(index, path)
        case ".json":
            save_json(index, path)
        case ".bin":
            save_bin(index, path)
        case other:
            raise ValueError(f"unknown index format {other!r}: use .bin, .pkl or .json")


@timed
def load(path: Path) -> InvertedIndex:
    with no_gc():
        return _load(path)


@contextmanager
def open_index(path: Path) -> Generator[InvertedIndex]:
    """``with open_index("index.bin") as ix: ...``

    Code before ``yield`` = ``__enter__`` (load), code in ``finally`` = ``__exit__``: it runs
    whether the ``with`` body finishes normally or raises, so the index is always closed and
    its cached query results dropped. The exception itself is re-raised (we do not swallow it).
    """
    index = load(path)
    log.info("opened %s: %r", path, index)
    try:
        yield index
    finally:
        from findex.ranking import ranked_ids

        ranked_ids.cache_clear()  # the cache holds references to the index
        index.close()
        log.info("closed %s", path)


def _load(path: Path) -> InvertedIndex:
    match path.suffix:
        case ".pkl" | ".pickle":
            obj = load_pickle(path)
            if not isinstance(obj, InvertedIndex):
                raise TypeError(f"{path} does not contain an InvertedIndex")
            return obj
        case ".json":
            return load_json(path)
        case ".bin":
            return load_bin(path)
        case other:
            raise ValueError(f"unknown index format {other!r}: use .bin, .pkl or .json")
