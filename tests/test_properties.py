"""Hypothesis properties: statements that must hold for *every* input, not one example."""

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from findex.corpus import Document
from findex.index import build_index
from findex.search import OPS
from findex.store import load, save
from findex.tokenize import tokenize

WORDS = st.sampled_from(["alpha", "beta", "gamma", "delta", "event", "loop", "київ", "x1"])
TEXTS = st.lists(st.lists(WORDS, max_size=12).map(" ".join), min_size=1, max_size=8)
SORTED_IDS = st.lists(st.integers(0, 60), max_size=40).map(lambda xs: sorted(set(xs)))


def docs_of(texts: list[str]) -> list[Document]:
    return [Document(i, f"d{i}", t) for i, t in enumerate(texts)]


@given(TEXTS, st.booleans(), st.sampled_from([".bin", ".json", ".pkl"]))
@settings(max_examples=60, deadline=None)
def test_load_save_round_trip(texts: list[str], positions: bool, ext: str) -> None:
    index = build_index(docs_of(texts), positions=positions)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"ix{ext}"
        save(index, path)
        back = load(path)
    assert back.postings == index.postings
    assert back.doc_lengths == index.doc_lengths
    assert back.doc_meta == index.doc_meta


@given(TEXTS)
def test_postings_sorted_unique_and_consistent(texts: list[str]) -> None:
    index = build_index(docs_of(texts))
    for term, plist in index.postings.items():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(set(ids))
        for p in plist:
            assert p.tf == list(tokenize(texts[p.doc_id])).count(term) > 0
    total_tf = sum(p.tf for pl in index.postings.values() for p in pl)
    assert sum(index.doc_lengths.values()) == total_tf


@given(SORTED_IDS, SORTED_IDS)
def test_merge_agrees_with_set_operations(a: list[int], b: list[int]) -> None:
    assert OPS["merge"]["AND"](a, b) == sorted(set(a) & set(b))
    assert OPS["merge"]["OR"](a, b) == sorted(set(a) | set(b))
    assert OPS["merge"]["NOT"](a, b) == sorted(set(a) - set(b))


@given(st.text())
def test_tokenize_is_idempotent(text: str) -> None:
    tokens = list(tokenize(text))
    assert list(tokenize(" ".join(tokens))) == tokens
