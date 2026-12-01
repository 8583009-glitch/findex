import gzip
import json
import logging
from pathlib import Path

import pytest

from findex.corpus import Document, iter_documents, list_paths


def test_directory_stream(corpus_dir: Path) -> None:
    docs = list(iter_documents(corpus_dir))
    assert [d.doc_id for d in docs] == list(range(8))
    assert docs[0].title == "pandas.io.parsers.readers"  # sorted paths: pandas/ < stdlib/
    assert all(isinstance(d, Document) for d in docs)


def test_next_is_lazy(corpus_dir: Path) -> None:
    gen = iter_documents(corpus_dir)
    first = next(gen)
    assert first.doc_id == 0
    gen.close()


def test_list_paths_sorted(corpus_dir: Path) -> None:
    paths = list_paths(corpus_dir)
    assert paths == sorted(paths) and len(paths) == 8


@pytest.mark.parametrize("gz", [False, True])
def test_jsonl(tmp_path: Path, gz: bool) -> None:
    lines = [{"title": "T1", "text": "hello"}, {"title": "T2", "text": "world", "url": "u2"}]
    raw = "\n".join(json.dumps(x) for x in lines) + "\n\nnot json\n"
    path = tmp_path / ("c.jsonl.gz" if gz else "c.jsonl")
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(raw)
    else:
        path.write_text(raw, encoding="utf-8")
    docs = list(iter_documents(path))
    assert [d.title for d in docs] == ["T1", "T2"]
    assert docs[1].path.endswith("#2")
    from findex.corpus import read_document_text, read_document_url

    assert read_document_text(docs[1].path) == "T2\n\nworld"
    assert read_document_url(docs[1].path) == "u2"


def test_bad_utf8_is_logged_not_fatal(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "bad.txt").write_bytes(b"ok \xff\xfe broken")
    with caplog.at_level(logging.WARNING):
        (doc,) = iter_documents(tmp_path)
    assert "�" in doc.text
    assert "bad UTF-8" in caplog.text


def test_lazy_and_eager_stats_agree(corpus_dir: Path) -> None:
    from findex.stats import eager_stats, lazy_stats, measure

    lazy, _, _ = measure(lazy_stats, corpus_dir)
    eager, _, _ = measure(eager_stats, corpus_dir, 5)
    assert lazy.documents == 8 and eager.documents == 5
    assert lazy_stats(corpus_dir, 5) == eager
