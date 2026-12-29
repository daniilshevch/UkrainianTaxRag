"""Reads a PDF file as a list of pages with clean text."""

import re
from collections.abc import Iterable

import pypdfium2 as pdfium

from tax_rag.parsing.alphabets import fix_mixed_alphabets

# pdfium puts this character in place of a hyphen and a line break after it.
_LINE_HYPHEN = "\ufffe"
_HYPHENATED = re.compile(rf"([\w’'ʼ-]*){_LINE_HYPHEN}([\w’'ʼ]*)")
_WORD = re.compile(r"[\w’'ʼ]+(?:-[\w’'ʼ]+)*")

# Characters of the Symbol and Wingdings fonts that have no Unicode value in the file.
_SYMBOLS = str.maketrans(
    {
        "\uf02a": "*",
        "\uf02d": "-",
        "\uf02f": "/",
        "\uf044": "Δ",
        "\uf06c": "●",
        "\uf0a1": "○",
        "\uf0b4": "×",
    }
)


class NoTextError(Exception):
    """The PDF has no text layer: it is probably a scan."""


def read_pages(source: bytes) -> list[str]:
    """Return the text of each page; pages[0] is page 1. A page without text is empty.

    Lines are the same as on the page, without empty lines and page numbers.
    """
    pages = clean_pages(_extract(source))
    if not any(pages):
        raise NoTextError("No text on any page: the file may be a scan")
    return pages


def clean_pages(pages: Iterable[str]) -> list[str]:
    cleaned = [_clean_lines(page.translate(_SYMBOLS)) for page in pages]
    cleaned = _remove_page_numbers(cleaned)
    texts = [fix_mixed_alphabets("\n".join(lines)) for lines in cleaned]
    return _restore_hyphenated(texts)


def _extract(source: bytes) -> list[str]:
    document = pdfium.PdfDocument(source)
    try:
        return [page.get_textpage().get_text_range() for page in document]
    finally:
        document.close()


def _clean_lines(page: str) -> list[str]:
    lines = (re.sub(r"\s+", " ", line).strip() for line in page.splitlines())
    return [line for line in lines if line]


def _remove_page_numbers(pages: list[list[str]]) -> list[list[str]]:
    """Remove a number alone on the first line if at least half of the pages have it.

    On a single page such a number may be a part of a table.
    """
    numbered = sum(bool(lines) and lines[0].isdecimal() for lines in pages)
    if len(pages) < 3 or numbered * 2 < len(pages):
        return pages
    return [lines[1:] if lines and lines[0].isdecimal() else lines for lines in pages]


def _restore_hyphenated(pages: list[str]) -> list[str]:
    """Decide if a hyphen at the end of a line belongs to the word.

    It is removed only if the document has the same word without it: "псевдомембра-нозний".
    Otherwise it stays, because most of such words are compounds: "шлунково-кишковий".
    """
    known = {word.lower() for page in pages for word in _WORD.findall(page)}

    def restore(match: re.Match[str]) -> str:
        left, right = match.groups()
        with_hyphen = f"{left}-{right}"
        joined = left + right
        is_split = joined.lower() in known and with_hyphen.lower() not in known
        return joined if is_split else with_hyphen

    return [_HYPHENATED.sub(restore, page) for page in pages]
