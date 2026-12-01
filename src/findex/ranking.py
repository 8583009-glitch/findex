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
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Protocol

from findex.corpus import read_document_text as read_document_text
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


Engine = Literal["numpy", "python"]


@lru_cache(maxsize=256)
def ranked_ids(
    index: Index, query: str, scorer: Scorer, k: int, engine: Engine = "python"
) -> tuple[tuple[int, float], ...]:
    """The cached query -> (doc_id, score) path. Hashable arguments only: Index hashes by
    identity, scorers are frozen dataclasses, the query is a string.

    ``engine="numpy"`` delegates to the vectorised twin in ``vector.py`` (Lab 8), which returns
    exactly the same tuple; ``"python"`` is the Lab 3 per-posting loop below.
    """
    if engine == "numpy":
        from findex.vector import ranked_ids_np

        return ranked_ids_np(index.numpy, query, scorer, k, index)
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
    index: Index, query: str, scorer: Scorer | None = None, k: int = 10, engine: Engine = "numpy"
) -> list[SearchResult]:
    scorer = scorer if scorer is not None else BM25()
    before = ranked_ids.cache_info().hits
    top = ranked_ids(index, query, scorer, k, engine)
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


def _term_hits(text: str, terms: set[str]) -> list[tuple[int, int, str]]:
    """(start, end, normalised term) of every token of ``text`` that is a query term.

    Fast path (Lab 8 hotspot): normalise the whole text once and let one regex built from
    the query terms find the hits in C. Valid only when normalisation maps characters 1:1:
    the text is already NFC (composition would shorten it) and ``casefold`` expands nothing
    (``ß`` -> ``ss``; casefold never shortens, so equal length means no expansion). Hypothesis
    found the case that "equal total length" alone misses: ``"ß_A\u0301"`` — NFC removes one
    character, casefold adds one. Otherwise fall back to normalising token by token.
    """
    if not terms:
        return []
    norm = normalize(text)
    if unicodedata.is_normalized("NFC", text) and len(norm) == len(text):
        alternation = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
        # a whole token: not glued to letters/digits, nor to an apostrophe+letter on either side
        pattern = re.compile(rf"(?<![^\W_])(?<![^\W_]')(?:{alternation})(?![^\W_])(?!'[^\W_])")
        return [(m.start(), m.end(), m.group()) for m in pattern.finditer(norm)]
    return [
        (m.start(), m.end(), tok)
        for m in WORD_RE.finditer(text)
        if (tok := normalize(m.group())) in terms
    ]


def make_snippet(text: str, terms: set[str], radius: int = 80) -> Snippet:
    """A window of ±``radius`` characters around the best match.

    "Best" = the match with the most *distinct* query terms within ``radius`` (two pointers over
    the sorted hits: O(hits), not O(hits²)). Offsets refer to the original text, so case and
    accents are preserved in the output.
    """
    hits = _term_hits(text, terms)
    if not hits:
        head = _WS_RE.sub(" ", text[: 2 * radius]).strip()
        return Snippet(head + ("…" if len(text) > 2 * radius else ""), ())
    best_start, best_count = hits[0][0], 0
    window: Counter[str] = Counter()
    lo_i = hi_i = 0
    for s, _, _ in hits:
        while hi_i < len(hits) and hits[hi_i][0] <= s + radius:
            window[hits[hi_i][2]] += 1
            hi_i += 1
        while hits[lo_i][0] < s - radius:
            window[hits[lo_i][2]] -= 1
            if not window[hits[lo_i][2]]:
                del window[hits[lo_i][2]]
            lo_i += 1
        if len(window) > best_count:
            best_start, best_count = s, len(window)
            if best_count == len(terms):
                break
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


def highlight_all(text: str, terms: set[str]) -> Snippet:
    """The whole text (whitespace kept) with every occurrence of ``terms`` marked."""
    return Snippet(text, tuple((s, e) for s, e, _ in _term_hits(text, terms)))
