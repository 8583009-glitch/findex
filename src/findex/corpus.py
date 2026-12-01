"""Lazy corpus reader: documents stream in one at a time, the corpus is never held in memory."""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

TEXT_SUFFIXES = (".txt", ".md")
JSONL_SUFFIXES = (".jsonl", ".jsonl.gz")


class Document(NamedTuple):
    doc_id: int
    path: str
    text: str

    @property
    def title(self) -> str:
        """First non-empty line of the text (our corpus puts the module name there)."""
        for line in self.text.splitlines():
            if line.strip():
                return line.strip()[:200]
        return Path(self.path).stem


def _read_text(path: Path) -> str:
    """Read one file as UTF-8. Undecodable bytes are replaced and logged — one bad file
    must not crash a long index build."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        log.warning("bad UTF-8 in %s (%s); decoding with errors='replace'", path, exc.reason)
        return data.decode("utf-8", errors="replace")


def list_paths(root: Path) -> list[Path]:
    """All text files under ``root`` in a stable (sorted) order.

    Only the *paths* are materialised (a few hundred KB for thousands of files) — never
    the texts. A stable order gives stable doc_ids between runs.
    """
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(TEXT_SUFFIXES))


def _iter_jsonl(path: Path, start_id: int) -> Iterator[Document]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        doc_id = start_id
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s:%d: invalid JSON line, skipped", path, lineno)
                continue
            text = obj.get("text", "")
            title = obj.get("title")
            if title and not text.startswith(title):
                text = f"{title}\n\n{text}"
            yield Document(doc_id, obj.get("url") or f"{path}#{lineno}", text)
            doc_id += 1


def iter_documents(root: Path) -> Iterator[Document]:
    """Yield documents one by one from a directory tree of ``.txt`` files or a JSON-lines file.

    A generator: calling it does no I/O; each ``next()`` opens exactly one file.
    """
    if root.is_file() and root.name.endswith(JSONL_SUFFIXES):
        yield from _iter_jsonl(root, 0)
        return
    for doc_id, path in enumerate(list_paths(root)):
        yield Document(doc_id, str(path), _read_text(path))
