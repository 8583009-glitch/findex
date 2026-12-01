"""Lab 8: the NumPy scorer must rank exactly like the Lab 3 Python scorer."""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from findex.corpus import Document
from findex.index import Index, build_index
from findex.ranking import BM25, Scorer, TfIdf, ranked_ids
from findex.store import save
from findex.vector import NumpyIndex, ranked_ids_np

QUERIES = [
    "csv", "event loop", "event OR loop", "the OR a", "coroutine OR thread NOT lock",
    '"event loop"', "(asyncio OR trio) NOT java", "NOT csv", "nothing-here", "a",
]  # fmt: skip


@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("scorer", [BM25(), TfIdf(), BM25(k1=0.9, b=0.0)])
@pytest.mark.parametrize("k", [1, 3, 100])
def test_identical_ranking(index: Index, query: str, scorer: Scorer, k: int) -> None:
    nx = NumpyIndex.from_index(index)
    expected = ranked_ids.__wrapped__(index, query, scorer, k)
    assert ranked_ids_np(nx, query, scorer, k, index) == expected


def test_from_bin_matches_from_index(index: Index, tmp_path: Path) -> None:
    path = tmp_path / "ix.bin"
    save(index, path)
    a, b = NumpyIndex.from_index(index), NumpyIndex.from_bin(path)
    c = NumpyIndex.from_bin(path, mmap=True)
    for other in (b, c):
        assert a.term_row == other.term_row
        assert np.array_equal(a.offsets, other.offsets)
        assert np.array_equal(a.doc_ids, other.doc_ids)
        assert np.array_equal(a.tfs, other.tfs)
        assert np.array_equal(a.doc_len, other.doc_len)
        assert a.avg_doc_length == other.avg_doc_length


WORDS = st.sampled_from(["alpha", "beta", "gamma", "delta", "eps", "zeta"])


@given(
    st.lists(st.lists(WORDS, min_size=1, max_size=30).map(" ".join), min_size=1, max_size=25),
    st.lists(WORDS, min_size=1, max_size=3),
    st.integers(1, 10),
)
@settings(max_examples=80, deadline=None)
def test_identical_ranking_property(texts: list[str], words: list[str], k: int) -> None:
    index = build_index([Document(i, str(i), t) for i, t in enumerate(texts)])
    nx = NumpyIndex.from_index(index)
    query = " OR ".join(words)
    for scorer in (BM25(), TfIdf()):
        assert ranked_ids_np(nx, query, scorer, k, index) == ranked_ids.__wrapped__(
            index, query, scorer, k
        )
