"""Ranked retrieval: swappable scorers, top-k with a heap, cached query path, snippets.

The flow of ``search(index, "a OR b c", scorer=BM25(), k=10)``:

1. ``parse`` the query into a tree (``query.py``) and ``evaluate`` it -> matching doc_ids;
2. for every *positive* term, walk its postings and add ``scorer.score(term, posting, index)``
   to the documents that matched;
3. ``heapq.nlargest(k, ...)`` -> the best k, as ``SearchResult`` objects.

Steps 1-3 are cached with ``functools.lru_cache`` on ``(index, query, scorer, k)``.
"""

from __future__ import annotations

import heapq
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

from findex.index import Index
from findex.models import Posting
from findex.query import parse
from findex.tokenize import WORD_RE, normalize
from findex.utils import timed

log = logging.getLogger(__name__)

ScorerName = Literal["bm25", "tfidf"]


class Scorer(Protocol):
    """Anything with this method is a scorer — no inheritance needed (structural typing)."""

    def score(self, term: str, posting: Posting, index: Index) -> float: ...


@dataclass(frozen=True, slots=True)
class TfIdf:
    """``(1 + ln tf) * ln(N / df)`` — sublinear tf, classic idf."""

    def score(self, term: str, posting: Posting, index: Index) -> float:
        df = index.df(term)
        if df == 0 or posting.tf == 0:
            return 0.0
        return (1.0 + math.log(posting.tf)) * math.log(index.num_docs / df)


@dataclass(frozen=True, slots=True)
class BM25:
    """Okapi BM25.

    ``idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))``

    * ``k1`` — tf saturation: the score approaches ``idf * (k1 + 1)`` as tf grows;
    * ``b`` — length normalisation: 0 = ignore document length, 1 = full normalisation.
    """

    k1: float = 1.5
    b: float = 0.75

    def idf(self, term: str, index: Index) -> float:
        n, df = index.num_docs, index.df(term)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, term: str, posting: Posting, index: Index) -> float:
        tf = posting.tf
        norm = 1.0 - self.b + self.b * index.doc_length(posting.doc_id) / index.avg_doc_length
        return self.idf(term, index) * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)


SCORERS: dict[str, Scorer] = {"bm25": BM25(), "tfidf": TfIdf()}


@dataclass(frozen=True, order=True, slots=True)
class SearchResult:
    """``order=True`` compares the fields in order — ``sort_key`` first, so ``sorted(results)``
    gives best score first and ties broken by doc_id."""

    sort_key: tuple[float, int] = field(init=False, repr=False)
    doc_id: int = field(compare=False)
    score: float = field(compare=False)
    title: str = field(compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sort_key", (-self.score, self.doc_id))


@lru_cache(maxsize=256)
def ranked_ids(index: Index, query: str, scorer: Scorer, k: int) -> tuple[tuple[int, float], ...]:
    """The cached query -> (doc_id, score) path. Hashable arguments only: Index hashes by
    identity, scorers are frozen dataclasses, the query is a string."""
    tree = parse(query)
    matched = set(tree.evaluate(index))
    if not matched:
        return ()
    scores: defaultdict[int, float] = defaultdict(float)
    for term in set(tree.terms()):
        for posting in index.get(term, ()):
            if posting.doc_id in matched:
                scores[posting.doc_id] += scorer.score(term, posting, index)
    for doc_id in matched:  # matched only through e.g. NOT: still a result, score 0
        scores.setdefault(doc_id, 0.0)
    top = heapq.nlargest(k, scores.items(), key=lambda kv: (kv[1], -kv[0]))
    return tuple(top)


@timed
def search(
    index: Index, query: str, scorer: Scorer | None = None, k: int = 10
) -> list[SearchResult]:
    scorer = scorer if scorer is not None else BM25()
    before = ranked_ids.cache_info().hits
    top = ranked_ids(index, query, scorer, k)
    if ranked_ids.cache_info().hits > before:
        log.info("cache hit for %r (%s)", query, ranked_ids.cache_info())
    return [SearchResult(doc_id, score, index.doc_meta[doc_id].title) for doc_id, score in top]


def count_matches(index: Index, query: str) -> int:
    return len(parse(query).evaluate(index))


# --------------------------------------------------------------------------- snippets
@dataclass(frozen=True, slots=True)
class Snippet:
    text: str
    spans: tuple[tuple[int, int], ...]  # (start, end) of highlighted terms inside ``text``

    def highlight(self, before: str = "**", after: str = "**") -> str:
        out: list[str] = []
        pos = 0
        for start, end in self.spans:
            out += [self.text[pos:start], before, self.text[start:end], after]
            pos = end
        out.append(self.text[pos:])
        return "".join(out)


_WS_RE = re.compile(r"\s+")


def make_snippet(text: str, terms: set[str], radius: int = 80) -> Snippet:
    """A window of ±``radius`` characters around the best match.

    "Best" = the match with the most *distinct* query terms within the window. Matching runs
    the corpus regex over the original text and compares *normalised* tokens, so offsets
    stay valid for the original text (case and accents are preserved in the output).
    """
    hits = [
        (m.start(), m.end(), tok)
        for m in WORD_RE.finditer(text)
        if (tok := normalize(m.group())) in terms
    ]
    if not hits:
        head = _WS_RE.sub(" ", text[: 2 * radius]).strip()
        return Snippet(head + ("…" if len(text) > 2 * radius else ""), ())
    best_start, best_count = hits[0][0], 0
    for s, _, _ in hits:
        distinct = len({t for s2, _, t in hits if abs(s2 - s) <= radius})
        if distinct > best_count:
            best_start, best_count = s, distinct
    lo, hi = max(0, best_start - radius), min(len(text), best_start + radius)
    while lo > 0 and not text[lo - 1].isspace():  # do not cut words in half
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1

    out = "…" if lo > 0 else ""
    spans: list[tuple[int, int]] = []
    pos = lo
    for s, e, _ in hits:
        if s < lo or e > hi:
            continue
        gap = _WS_RE.sub(" ", text[pos:s])
        out += gap.lstrip() if pos == lo else gap
        spans.append((len(out), len(out) + e - s))
        out += text[s:e]
        pos = e
    out += _WS_RE.sub(" ", text[pos:hi]).rstrip()
    if hi < len(text):
        out += "…"
    return Snippet(out, tuple(spans))


def read_document_text(path: str) -> str:
    """Re-read a document's text for snippets (the index does not store texts)."""
    if "#" in path and path.split("#", 1)[0].endswith((".jsonl", ".jsonl.gz")):
        import gzip
        import json

        file, line = path.rsplit("#", 1)
        opener = gzip.open if file.endswith(".gz") else open
        with opener(file, "rt", encoding="utf-8") as f:
            for i, raw in enumerate(f, 1):
                if i == int(line):
                    obj = json.loads(raw)
                    return f"{obj.get('title', '')}\n\n{obj.get('text', '')}"
        return ""
    return Path(path).read_text(encoding="utf-8", errors="replace")
