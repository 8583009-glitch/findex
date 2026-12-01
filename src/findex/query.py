"""Query language: a recursive-descent parser producing a tree of nodes.

Grammar (lowest precedence first)::

    query    := or_expr EOF
    or_expr  := and_expr ("OR" and_expr)*
    and_expr := not_expr (["AND"] not_expr)*        # juxtaposition = implicit AND
    not_expr := "NOT" not_expr | atom
    atom     := "(" or_expr ")" | '"' words '"' | WORD

so ``a OR b c`` parses as ``Or(a, And(b, c))``: AND binds tighter than OR, exactly like
``*`` binds tighter than ``+``. Each grammar rule is one method of ``Parser``.

Nodes are frozen dataclasses — ``__eq__`` comes for free, so tests compare *trees*:
``parse("a OR b c") == Or(Term("a"), And(Term("b"), Term("c")))``. Nodes also overload
``&``, ``|`` and ``~`` so trees can be built in Python: ``Term("a") | Term("b") & ~Term("c")``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass

from findex.index import Index
from findex.models import Posting
from findex.tokenize import tokenize

log = logging.getLogger(__name__)


class QuerySyntaxError(ValueError):
    """Raised for malformed queries; the message is meant for the end user."""


# --------------------------------------------------------------------------- sorted-list ops
# Lab 2 showed that for our postings lengths the set-based operations (run in C) beat the
# pure-Python two-pointer merge, so the evaluator uses sets and returns sorted lists.
def _and(a: list[int], b: list[int]) -> list[int]:
    return sorted(set(a).intersection(b))


def _or(a: list[int], b: list[int]) -> list[int]:
    return sorted(set(a).union(b))


def _minus(a: list[int], b: list[int]) -> list[int]:
    return sorted(set(a).difference(b))


# --------------------------------------------------------------------------- nodes
class Node:
    """Base class: operator overloading shared by every node type."""

    __slots__ = ()  # so the slotted dataclass subclasses really have no __dict__

    def __and__(self, other: Node) -> And:
        return And(self, other)

    def __or__(self, other: Node) -> Or:
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)

    def evaluate(self, index: Index) -> list[int]:
        """Sorted doc_ids matching this sub-query."""
        raise NotImplementedError

    def terms(self) -> Iterator[str]:
        """Positive terms (not under a NOT) — the ones ranking should score."""
        return iter(())


@dataclass(frozen=True, slots=True)
class Term(Node):
    text: str

    def evaluate(self, index: Index) -> list[int]:
        return index.doc_ids(self.text)

    def terms(self) -> Iterator[str]:
        yield self.text


@dataclass(frozen=True, slots=True)
class Phrase(Node):
    words: tuple[str, ...]

    def evaluate(self, index: Index) -> list[int]:
        if not self.words:
            return []
        candidates = index.doc_ids(self.words[0])
        for w in self.words[1:]:
            candidates = _and(candidates, index.doc_ids(w))
        if not index.positions:
            log.warning(
                "index has no positions: phrase %r evaluated as AND (rebuild with --positions)",
                " ".join(self.words),
            )
            return candidates
        lists = [{p.doc_id: p for p in index.get(w, ())} for w in self.words]
        return [d for d in candidates if _phrase_in([pl[d] for pl in lists])]

    def terms(self) -> Iterator[str]:
        yield from self.words


def _phrase_in(postings: list[Posting]) -> bool:
    """Is there a start position p with word i at position p + i for every i?"""
    later = [set(p.positions) for p in postings[1:]]
    return any(
        all(start + i + 1 in pos for i, pos in enumerate(later)) for start in postings[0].positions
    )


@dataclass(frozen=True, slots=True)
class And(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> list[int]:
        # `a NOT b` -> And(a, Not(b)): compute as a difference, never materialise "all docs".
        if isinstance(self.right, Not):
            return _minus(self.left.evaluate(index), self.right.child.evaluate(index))
        if isinstance(self.left, Not):
            return _minus(self.right.evaluate(index), self.left.child.evaluate(index))
        return _and(self.left.evaluate(index), self.right.evaluate(index))

    def terms(self) -> Iterator[str]:
        yield from self.left.terms()
        yield from self.right.terms()


@dataclass(frozen=True, slots=True)
class Or(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index) -> list[int]:
        return _or(self.left.evaluate(index), self.right.evaluate(index))

    def terms(self) -> Iterator[str]:
        yield from self.left.terms()
        yield from self.right.terms()


@dataclass(frozen=True, slots=True)
class Not(Node):
    child: Node

    def evaluate(self, index: Index) -> list[int]:
        return _minus(index.all_doc_ids(), self.child.evaluate(index))

    # terms(): nothing — excluded words must not contribute to a document's score


# --------------------------------------------------------------------------- lexer
_TOKEN_RE = re.compile(r'\s*(?:(?P<lpar>\()|(?P<rpar>\))|"(?P<phrase>[^"]*)"|(?P<word>[^\s()"]+))')
_KEYWORDS = {"AND", "OR", "NOT"}


@dataclass(frozen=True, slots=True)
class Tok:
    kind: str  # lpar | rpar | phrase | word | AND | OR | NOT
    value: str


def lex(query: str) -> list[Tok]:
    toks: list[Tok] = []
    pos = 0
    query = query.rstrip()
    while pos < len(query):
        m = _TOKEN_RE.match(query, pos)
        if m is None or m.end() == pos:
            raise QuerySyntaxError(f"unexpected character at position {pos}: {query[pos:]!r}")
        pos = m.end()
        kind = m.lastgroup or "word"
        value = m.group(kind)
        if kind == "word" and value in _KEYWORDS:  # operators are case-sensitive: `or` is a word
            kind = value
        toks.append(Tok(kind, value))
    return toks


# --------------------------------------------------------------------------- parser
class Parser:
    def __init__(self, query: str) -> None:
        self.toks = lex(query)
        self.i = 0

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.toks:
            raise QuerySyntaxError("empty query")
        node = self.or_expr()
        if (tok := self.peek()) is not None:
            raise QuerySyntaxError(f"unexpected {tok.value!r}")
        return node

    def or_expr(self) -> Node:
        node = self.and_expr()
        while (tok := self.peek()) is not None and tok.kind == "OR":
            self.take()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.not_expr()
        while (tok := self.peek()) is not None and tok.kind not in ("OR", "rpar"):
            if tok.kind == "AND":
                self.take()
            node = And(node, self.not_expr())
        return node

    def not_expr(self) -> Node:
        tok = self.peek()
        if tok is not None and tok.kind == "NOT":
            self.take()
            return Not(self.not_expr())
        return self.atom()

    def atom(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise QuerySyntaxError("query ends where a term was expected")
        self.take()
        if tok.kind == "lpar":
            node = self.or_expr()
            close = self.peek()
            if close is None or close.kind != "rpar":
                raise QuerySyntaxError("missing ')'")
            self.take()
            return node
        if tok.kind == "phrase":
            words = tuple(tokenize(tok.value))
            if not words:
                raise QuerySyntaxError('empty phrase ""')
            return Term(words[0]) if len(words) == 1 else Phrase(words)
        if tok.kind == "word":
            words = tuple(tokenize(tok.value))
            if not words:
                raise QuerySyntaxError(f"{tok.value!r} contains no searchable characters")
            # an identifier like read_csv becomes the phrase "read csv"
            return Term(words[0]) if len(words) == 1 else Phrase(words)
        raise QuerySyntaxError(f"unexpected {tok.value!r}")


def parse(query: str) -> Node:
    return Parser(query).parse()
