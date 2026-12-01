import pytest

from findex.query import And, Not, Or, Phrase, QuerySyntaxError, Term, parse


@pytest.mark.parametrize(
    ("query", "tree"),
    [
        ("a", Term("a")),
        ("a b", And(Term("a"), Term("b"))),
        ("a AND b", And(Term("a"), Term("b"))),
        ("a OR b c", Or(Term("a"), And(Term("b"), Term("c")))),
        ("(a OR b) c", And(Or(Term("a"), Term("b")), Term("c"))),
        ("a NOT b", And(Term("a"), Not(Term("b")))),
        ("NOT NOT a", Not(Not(Term("a")))),
        ('"event loop" asyncio', And(Phrase(("event", "loop")), Term("asyncio"))),
        ("read_csv", Phrase(("read", "csv"))),
        ("Python", Term("python")),
        ("a OR b OR c", Or(Or(Term("a"), Term("b")), Term("c"))),
        (
            'python AND (async OR await) NOT java "event loop"',
            And(
                And(And(Term("python"), Or(Term("async"), Term("await"))), Not(Term("java"))),
                Phrase(("event", "loop")),
            ),
        ),
    ],
)
def test_parse_trees(query: str, tree: object) -> None:
    assert parse(query) == tree


def test_operators_build_same_tree() -> None:
    a, b, c = Term("a"), Term("b"), Term("c")
    assert (a | b & ~c) == Or(a, And(b, Not(c)))


@pytest.mark.parametrize("bad", ["", "(a OR b", "a )", "OR", "a OR", '""', "---"])
def test_syntax_errors(bad: str) -> None:
    with pytest.raises(QuerySyntaxError):
        parse(bad)


def test_lowercase_or_is_a_word() -> None:
    assert parse("this or that") == And(And(Term("this"), Term("or")), Term("that"))
