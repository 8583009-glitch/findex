"""Shared fixtures: a tiny on-disk corpus and an index built from it.

The index fixture is *session*-scoped (built once). Tests must treat it as read-only:
a test that mutated it would silently change the input of every test that runs after it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.index import Index, build_index

CORPUS = {
    "stdlib/asyncio.events.txt": "asyncio.events\n\nEvent loop and event loop policy. "
    "The event loop runs coroutines and callbacks.",
    "stdlib/asyncio.tasks.txt": "asyncio.tasks\n\nSupport for tasks, coroutines and the "
    "scheduler. A task wraps a coroutine; await it to get the result.",
    "stdlib/threading.txt": "threading\n\nThread module emulating a subset of Java's "
    "threading model. A Lock protects shared state between threads.",
    "stdlib/csv.txt": "csv\n\nCSV parsing and writing. The reader iterates over lines "
    "of a CSV file and yields rows.",
    "stdlib/argparse.txt": "argparse\n\nCommand-line parsing library. Parse command line "
    "arguments into a namespace.",
    "pandas/pandas.io.parsers.readers.txt": "pandas.io.parsers.readers\n\nread_csv: read a "
    "comma-separated values (csv) file into a DataFrame.",
    "trio/trio.txt": "trio\n\nTrio — a friendly library for async concurrency and I/O. "
    "Structured concurrency with nurseries instead of a global event loop.",
    "uk/пошук.txt": "пошук\n\nПошукова система шукає документи. П’ять слів про Київ.",
}


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("corpus")
    for rel, text in CORPUS.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def index(corpus_dir: Path) -> Index:
    return build_index(iter_documents(corpus_dir), positions=True)


def same_index(a: Index, b: Index) -> bool:
    """Index equality is identity (it is a resource); tests compare the content."""
    return (
        a.postings == b.postings
        and a.doc_lengths == b.doc_lengths
        and a.doc_meta == b.doc_meta
        and a.positions == b.positions
    )
