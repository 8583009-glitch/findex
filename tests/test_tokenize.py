"""Tokenizer checks (plain asserts for Lab 1; pytest collects them too)."""

import inspect
import unicodedata

from findex.corpus import iter_documents
from findex.tokenize import tokenize


def toks(text: str) -> list[str]:
    return list(tokenize(text))


def test_is_generator() -> None:
    assert inspect.isgeneratorfunction(tokenize)
    assert inspect.isgeneratorfunction(iter_documents)


def test_mixed_case() -> None:
    assert toks("Python PYTHON python") == ["python", "python", "python"]


def test_casefold_not_lower() -> None:
    # 'ß'.lower() == 'ß' but casefold gives 'ss', so STRASSE matches Straße
    assert toks("Straße") == toks("STRASSE") == ["strasse"]


def test_cyrillic() -> None:
    assert toks("Пошукова система, Київ!") == ["пошукова", "система", "київ"]


def test_combining_mark_accent() -> None:
    composed = "café"
    decomposed = "café"
    assert composed != decomposed  # different code points, same picture
    assert unicodedata.normalize("NFC", decomposed) == composed
    assert toks(decomposed) == toks(composed) == ["café"]


def test_punctuation() -> None:
    assert toks("Hello, world! (yes) ... [no]") == ["hello", "world", "yes", "no"]


def test_empty_string() -> None:
    assert toks("") == []
    assert toks("  \n\t ...") == []


def test_apostrophes() -> None:
    assert toks("don't") == ["don't"]
    assert toks("п’ять п'ять пʼять") == ["п'ять", "п'ять", "п'ять"]
    assert toks("'quoted'") == ["quoted"]


def test_hyphens_and_underscores_split() -> None:
    assert toks("thread-safe read_csv") == ["thread", "safe", "read", "csv"]


def test_digits() -> None:
    assert toks("Python 3.13 uses utf-8 and float64") == [
        "python",
        "3",
        "13",
        "uses",
        "utf",
        "8",
        "and",
        "float64",
    ]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all tokenizer checks passed")
