import logging

import pytest

from findex.corpus import Document
from findex.index import Index, build_index
from findex.models import Posting
from findex.ranking import BM25, SearchResult, TfIdf, make_snippet, ranked_ids, search
from findex.store import open_index, save

FILLER = " ".join(f"filler{i}" for i in range(200))
DOCS = [
    Document(0, "0", "common rare"),
    Document(1, "1", "common common common words here"),
    Document(2, "2", "short match"),
    Document(3, "3", f"match {FILLER}"),
    Document(4, "4", "the event loop runs the event handlers"),
    Document(5, "5", "loop event: not a phrase here"),
] + [Document(i, str(i), "common filler text") for i in range(6, 12)]


@pytest.fixture(scope="module")
def ix() -> Index:
    return build_index(DOCS, positions=True)


def test_dunder_methods(ix: Index) -> None:
    assert "common" in ix and "nope" not in ix
    assert len(ix) == len(list(ix))
    assert ix["rare"] == [Posting(0, 1, (1,))]
    with pytest.raises(KeyError):
        ix["nope"]
    assert repr(ix).startswith("Index(docs=12,")
    assert ix.num_docs == 12
    assert ix.df("common") == 8
    assert ix.avg_doc_length == pytest.approx(sum(ix.doc_lengths.values()) / 12)


@pytest.mark.parametrize("scorer", [BM25(), TfIdf()])
def test_rare_term_outranks_common(ix: Index, scorer) -> None:
    top = search(ix, "common OR rare", scorer, k=1)[0]
    assert top.doc_id == 0


def test_bm25_saturates(ix: Index) -> None:
    bm25 = BM25()
    s = [bm25.score("common", Posting(1, tf), ix) for tf in (1, 19, 20)]
    assert s[2] - s[1] < 0.02 * s[2]
    assert s[2] < bm25.idf("common", ix) * (bm25.k1 + 1)


def test_short_doc_beats_long_doc(ix: Index) -> None:
    results = search(ix, "match", BM25(), k=2)
    assert [r.doc_id for r in results] == [2, 3]


def test_phrase_needs_adjacent_positions(ix: Index) -> None:
    assert [r.doc_id for r in search(ix, '"event loop"')] == [4]


def test_search_result_ordering() -> None:
    a, b, c = SearchResult(1, 2.0, "a"), SearchResult(2, 5.0, "b"), SearchResult(0, 2.0, "c")
    assert sorted([a, b, c]) == [b, c, a]


def test_lru_cache_hit_is_logged(ix: Index, caplog: pytest.LogCaptureFixture) -> None:
    ranked_ids.cache_clear()
    with caplog.at_level(logging.INFO):
        search(ix, "common", k=3)
        search(ix, "common", k=3)
    assert ranked_ids.cache_info().hits == 1
    assert any("cache hit" in r.message for r in caplog.records)
    assert any("search took" in r.message for r in caplog.records)


def test_open_index_closes_on_exception(ix: Index, tmp_path) -> None:
    path = tmp_path / "ix.bin"
    save(ix, path)
    with pytest.raises(RuntimeError), open_index(path) as opened:
        assert len(opened) > 0
        raise RuntimeError("boom")
    assert opened.closed and len(opened) == 0


def test_snippet_highlights_and_windows() -> None:
    text = "x " * 200 + "The Event Loop is here. " + "y " * 200
    snip = make_snippet(text, {"event", "loop"}, radius=30)
    assert "**Event** **Loop**" in snip.highlight()
    assert snip.text.startswith("…") and snip.text.endswith("…")
    assert len(snip.text) < 100


def test_snippet_without_match_returns_head() -> None:
    assert make_snippet("hello world", {"zzz"}).text == "hello world"
