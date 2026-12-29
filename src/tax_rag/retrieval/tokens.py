"""Splits text into words for keyword search."""

import re
import unicodedata

from tax_rag.parsing.alphabets import fix_mixed_alphabets
from tax_rag.parsing.normalize import normalize_text

_LETTER = r"[^\W\d_]"
# A number stays whole: "291.4" and "39-1" are names of points, and "0,5" is one value.
_TOKEN = re.compile(rf"\d+(?:[.,-]\d+)*|{_LETTER}+(?:'{_LETTER}+)*")
_SAME_CHARACTERS = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "`": "'", "–": "-", "‑": "-"})
_INVISIBLE = re.compile("[\u00ad\u0301]")  # Soft hyphen, stress mark


def clean_query(text: str) -> str:
    """Repair a question in the same way as the documents were repaired by the parsers."""
    return fix_mixed_alphabets(normalize_text(text))


def tokenize(text: str) -> list[str]:
    """Return lowercase words and numbers.

    Documents and questions must go through this same function: a word that is written
    differently on one side is never found. Word forms are not merged: "податок" and
    "податку" are different tokens.
    """
    tokens = []
    for line in text.splitlines():  # Numbers of different lines must not be joined
        line = _INVISIBLE.sub("", unicodedata.normalize("NFC", clean_query(line)))
        tokens += _TOKEN.findall(line.translate(_SAME_CHARACTERS).lower())
    return [t.replace(",", ".") if t[0].isdigit() else t for t in tokens]
