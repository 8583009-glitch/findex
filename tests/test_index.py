from pathlib import Path

import pytest

from findex.corpus import Document
from findex.index import build_index
from findex.models import DocMeta, Posting
from findex.search import OPS, boolean_search
from findex.store import load, save

DOCS = [
    Document(0, "a.txt", "asyncio\n\nThe event loop runs coroutines. Await a task."),
    Document(1, "b.txt", "threading\n\nThreads share memory. A lock protects the counter."),
    Document(2, "c.txt", "csv\n\nRead and write CSV files. The reader yields rows."),
    Document(3, "d.txt", "trio\n\nStructured concurrency: an event loop with nurseries, await."),
]


@pytest.fixture
def index():
    return build_index(DOCS, positions=True)


def test_postings_sorted_and_hashable(index) -> None:
    for plist in index.postings.values():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(ids)
    assert len({Posting(1, 2), Posting(1, 2), Posting(2, 1)}) == 2
    assert len({DocMeta(0, "a", "t"), DocMeta(0, "a", "t")}) == 1


def test_doc_lengths_and_meta(index) -> None:
    assert index.num_docs == 4
    assert index.doc_meta[2].title == "csv"
    assert index.doc_lengths[0] == 9


def test_positions(index) -> None:
    (p,) = [p for p in index.postings["event"] if p.doc_id == 0]
    assert p.positions == (2,)


@pytest.mark.parametrize("engine", ["merge", "set"])
def test_boolean(index, engine) -> None:
    assert boolean_search(index, "event loop", engine) == [0, 3]
    assert boolean_search(index, "event loop NOT trio", engine) == [0]
    assert boolean_search(index, "csv OR threads", engine) == [1, 2]
    assert boolean_search(index, "NOT await", engine) == [1, 2]


@pytest.mark.parametrize("op", ["AND", "OR", "NOT"])
def test_merge_equals_set(op) -> None:
    a, b = [1, 3, 5, 7, 9], [2, 3, 4, 9, 10]
    assert OPS["merge"][op](a, b) == OPS["set"][op](a, b)


@pytest.mark.parametrize("ext", [".pkl", ".json", ".bin"])
def test_round_trip(index, tmp_path: Path, ext) -> None:
    path = tmp_path / f"ix{ext}"
    save(index, path)
    back = load(path)
    assert back.postings == index.postings
    assert back.doc_meta == index.doc_meta
    assert back.doc_lengths == index.doc_lengths
