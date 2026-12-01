"""Parallel indexing: split the corpus into chunks of *paths*, index each chunk independently
(``build_partial``), then combine the partial indexes (``merge``).

    serial    : merge([build_partial(Chunk(0, all_paths))])
    threads   : ThreadPoolExecutor   — same functions, shared memory, one GIL
    processes : ProcessPoolExecutor  — same functions, separate interpreters ("spawn")

Design rules that make this work:

* ``build_partial`` is a **module-level** function and takes/returns only picklable data, so a
  process pool can ship it to a worker (a lambda or nested function cannot be pickled).
* Workers receive **paths**, never loaded documents: sending text to a process means pickling
  it, which costs more than reading the file in the worker.
* doc_ids are **assigned up front**: chunk *i* owns the range ``[start_i, start_i + len_i)``,
  so ids are globally unique without any coordination and ``merge`` only has to
  *concatenate* postings in chunk order to keep them sorted.
* Partial postings are compact ``array('I')`` blocks (cheap to pickle); ``Posting`` objects are
  created once, in ``merge``.
* No shared mutable state between workers -> nothing to lock, also on free-threaded 3.13t.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from findex.corpus import read_text
from findex.index import Index
from findex.models import DocMeta, Posting
from findex.tokenize import tokenize, tokens
from findex.utils import no_gc

log = logging.getLogger(__name__)

ExecutorName = Literal["serial", "threads", "processes"]

# term -> (doc_ids, tfs, positions concatenated in doc order; empty without positions)
Postings = dict[str, tuple[array[int], array[int], array[int]]]


@dataclass(frozen=True, slots=True)
class Chunk:
    start: int  # first doc_id of this chunk
    paths: tuple[Path, ...]
    positions: bool = False


@dataclass(slots=True)
class PartialIndex:
    start: int
    postings: Postings = field(default_factory=Postings)
    doc_lengths: dict[int, int] = field(default_factory=dict[int, int])
    doc_meta: list[DocMeta] = field(default_factory=list[DocMeta])


def _first_line(text: str, path: Path) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:200]
    return path.stem


def build_partial(chunk: Chunk) -> PartialIndex:
    """Index one chunk of files. Runs in a worker; reads the files itself."""
    part = PartialIndex(chunk.start)
    postings: defaultdict[str, tuple[array[int], array[int], array[int]]] = defaultdict(
        lambda: (array("I"), array("I"), array("I"))
    )
    for offset, path in enumerate(chunk.paths):
        doc_id = chunk.start + offset
        text = read_text(path)
        if chunk.positions:
            where: defaultdict[str, list[int]] = defaultdict(list)
            for i, tok in enumerate(tokenize(text)):
                where[tok].append(i)
            for term, pos in where.items():
                ids, tfs, flat = postings[term]
                ids.append(doc_id)
                tfs.append(len(pos))
                flat.extend(pos)
            length = sum(len(p) for p in where.values())
        else:
            counts = Counter(tokens(text))
            for term, tf in counts.items():
                ids, tfs, _ = postings[term]
                ids.append(doc_id)
                tfs.append(tf)
            length = counts.total()
        part.doc_lengths[doc_id] = length
        part.doc_meta.append(DocMeta(doc_id, str(path), _first_line(text, path)))
    part.postings = dict(postings)
    return part


def merge(partials: Iterable[PartialIndex], *, positions: bool = False) -> Index:
    """Combine partial indexes into one ``Index``.

    Chunks own disjoint, increasing doc_id ranges, so processing them in ``start`` order and
    *appending* gives sorted postings — a k-way merge degenerates into concatenation.
    """
    postings: dict[str, list[Posting]] = {}
    doc_lengths: dict[int, int] = {}
    doc_meta: dict[int, DocMeta] = {}
    for part in sorted(partials, key=lambda p: p.start):
        for term, (ids, tfs, flat) in part.postings.items():
            target = postings.get(term)
            if target is None:
                target = postings[term] = []
            if positions:
                pos = 0
                for doc_id, tf in zip(ids, tfs, strict=True):
                    target.append(Posting(doc_id, tf, tuple(flat[pos : pos + tf])))
                    pos += tf
            else:
                target.extend(map(Posting, ids, tfs))
        doc_lengths.update(part.doc_lengths)
        doc_meta.update((m.doc_id, m) for m in part.doc_meta)
    return Index(postings, doc_lengths, doc_meta, positions=positions)


def make_chunks(paths: Sequence[Path], n_chunks: int, *, positions: bool = False) -> list[Chunk]:
    """Split ``paths`` into ``n_chunks`` contiguous chunks of near-equal size."""
    n_chunks = max(1, min(n_chunks, len(paths) or 1))
    size, extra = divmod(len(paths), n_chunks)
    chunks: list[Chunk] = []
    start = 0
    for i in range(n_chunks):
        end = start + size + (1 if i < extra else 0)
        chunks.append(Chunk(start, tuple(paths[start:end]), positions))
        start = end
    return chunks


@dataclass(frozen=True, slots=True)
class BuildTimings:
    partial_s: float  # wall time of the parallel phase
    merge_s: float  # wall time of the serial merge


def _executor(kind: ExecutorName, workers: int) -> Executor | None:
    if kind == "threads":
        return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="findex")
    if kind == "processes":
        # "spawn" = a fresh interpreter that imports findex and unpickles the arguments. It is
        # the only method on Windows/macOS and avoids fork's copied locks/threads on Linux.
        # The caller's entry point must be under `if __name__ == "__main__"` (console scripts
        # and `python -m` are), otherwise every child would re-run the launching code.
        ctx = multiprocessing.get_context("spawn")
        return ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
    return None


def build_parallel(
    paths: Sequence[Path],
    *,
    workers: int = 1,
    executor: ExecutorName = "serial",
    positions: bool = False,
    chunks_per_worker: int = 2,
    on_chunk_done: Callable[[int], None] | None = None,
) -> tuple[Index, BuildTimings]:
    """Index ``paths`` with the chosen executor. Same ``build_partial``/``merge`` everywhere.

    A failing worker makes the whole build fail with the worker's original exception (for
    processes, its remote traceback is chained as ``__cause__``); remaining chunks are
    cancelled instead of waiting forever.
    """
    t0 = time.perf_counter()
    if executor == "serial":
        chunks = make_chunks(paths, 1, positions=positions)
        partials: list[PartialIndex] = [build_partial(chunks[0])]
        if on_chunk_done:
            on_chunk_done(len(paths))
    else:
        chunks = make_chunks(paths, workers * chunks_per_worker, positions=positions)
        pool = _executor(executor, workers)
        assert pool is not None
        partials: list[PartialIndex] = []
        try:
            futures: dict[Future[PartialIndex], Chunk] = {
                pool.submit(build_partial, c): c for c in chunks
            }
            for fut in as_completed(futures):
                partials.append(fut.result())  # re-raises the worker's exception here
                if on_chunk_done:
                    on_chunk_done(len(futures[fut].paths))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    t1 = time.perf_counter()
    with no_gc():
        index = merge(partials, positions=positions)
    t2 = time.perf_counter()
    log.info(
        "%s x%d: %d chunks, partial %.2f s, merge %.2f s",
        executor,
        workers,
        len(chunks),
        t1 - t0,
        t2 - t1,
    )
    return index, BuildTimings(t1 - t0, t2 - t1)


def default_workers() -> int:
    return os.cpu_count() or 1
