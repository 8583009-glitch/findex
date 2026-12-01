"""Streaming tokenizer.

Pipeline for one text: ``NFC`` normalisation -> ``casefold()`` -> ``re.finditer`` over
the word pattern below. Tokens are yielded one at a time (``finditer`` never builds a list).

Policy (decided for an API-documentation corpus):

* **Letters and digits** form tokens; any Unicode letter counts (``\\w`` minus ``_``), so
  Cyrillic, accented Latin, CJK all work.
* **Underscore splits**: ``read_csv`` -> ``read``, ``csv``. Users type "read csv" far more often
  than the identifier, and phrase search ("read csv") still finds the identifier.
* **Hyphens split**: ``thread-safe`` -> ``thread``, ``safe``; ``utf-8`` -> ``utf``, ``8``.
* **Digits**: numbers are kept as tokens (``3``, ``13`` from ``3.13``); mixed tokens stay whole
  (``float64``, ``utf8``, ``x86``).
* **Apostrophes**: an apostrophe *between* two letters is part of the word (``don't``,
  ``п'ять``); typographic variants (’ ʼ ‘ ´) are mapped to ``'`` first. Leading/trailing
  apostrophes (quotes) are dropped.
* No stop-word removal and no stemming: BM25's IDF already down-weights ``the``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

# [^\W_] = a "word" character that is not "_" -> Unicode letters and digits.
WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "´": "'"})


def normalize(text: str) -> str:
    """NFC + casefold + unify apostrophes. Used for tokens *and* for snippet matching."""
    return unicodedata.normalize("NFC", text).casefold().translate(_APOSTROPHES)


def tokenize(text: str) -> Iterator[str]:
    """Yield normalised tokens of ``text`` lazily."""
    for match in WORD_RE.finditer(normalize(text)):
        yield match.group()


def tokenize_with_offsets(text: str) -> Iterator[tuple[str, int]]:
    """Yield ``(token, start_offset)``; offsets refer to the normalised text."""
    for match in WORD_RE.finditer(normalize(text)):
        yield match.group(), match.start()


def tokens(text: str) -> list[str]:
    """All tokens of ``text`` as a list, in one C-level ``re.findall`` call.

    Same tokens as ``list(tokenize(text))`` (tested), but without resuming a Python generator
    frame 3 million times. Lab 8 hotspot #1: the index build uses this when it needs counts
    only; the generator stays the streaming API (Lab 1) and the positions path.
    """
    return WORD_RE.findall(normalize(text))
