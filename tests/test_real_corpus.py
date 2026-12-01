"""End-to-end checks on the real corpus. Slow (~5 s), skipped when data/pydocs is absent.

Run only these:  pytest -m slow      Skip them:  pytest -m "not slow"
"""

from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.index import build_index
from findex.ranking import BM25, search

CORPUS = Path(__file__).parent.parent / "data" / "pydocs"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not CORPUS.exists(), reason="corpus not built (scripts/build_corpus.py)"),
]


def test_real_corpus_rankings() -> None:
    index = build_index(iter_documents(CORPUS))
    assert index.num_docs > 1000
    top = [r.title for r in search(index, "fast OR fourier OR transform", BM25(), k=5)]
    assert any(t.startswith(("numpy.fft", "scipy.fft")) for t in top)
    top = [r.title for r in search(index, "parse OR command OR line OR arguments", BM25(), k=5)]
    assert "argparse" in top
