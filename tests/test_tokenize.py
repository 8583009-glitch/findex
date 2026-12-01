"""Tokenizer: policy from tokenize.py's docstring, one case per row."""

import inspect
import unicodedata

import pytest

from findex.corpus import iter_documents
from findex.tokenize import normalize, tokenize, tokenize_with_offsets


def toks(text: str) -> list[str]:
    return list(tokenize(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python PYTHON python", ["python"] * 3),
        ("Straße", ["strasse"]),  # casefold, not lower()
        ("STRASSE", ["strasse"]),
        ("Пошукова система, Київ!", ["пошукова", "система", "київ"]),
        ("café", ["café"]),  # combining acute accent -> NFC
        ("café", ["café"]),
        ("Hello, world! (yes) ... [no]", ["hello", "world", "yes", "no"]),
        ("", []),
        ("  \n\t ...", []),
        ("don't", ["don't"]),
        ("п’ять п'ять пʼять", ["п'ять"] * 3),
        ("'quoted'", ["quoted"]),
        ("thread-safe", ["thread", "safe"]),
        ("read_csv", ["read", "csv"]),
        ("Python 3.13", ["python", "3", "13"]),
        ("utf-8 float64", ["utf", "8", "float64"]),
        ("東京 タワー", ["東京", "タワー"]),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert toks(text) == expected


def test_generators() -> None:
    assert inspect.isgeneratorfunction(tokenize)
    assert inspect.isgeneratorfunction(iter_documents)


def test_nfc_makes_equal() -> None:
    assert "café" != "café"
    assert unicodedata.normalize("NFC", "café") == "café"
    assert normalize("CAFÉ") == "café"


def test_offsets() -> None:
    assert list(tokenize_with_offsets("a bc")) == [("a", 0), ("bc", 2)]


@pytest.mark.parametrize("text", ["", "Hello, World", "п’ять café́ read_csv 3.13", "'x' y'"])
def test_tokens_list_equals_generator(text: str) -> None:
    from findex.tokenize import tokens

    assert tokens(text) == list(tokenize(text))
