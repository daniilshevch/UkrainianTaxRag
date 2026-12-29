"""Turns the pages of a PDF into blocks: one paragraph of one page is one block."""

import re

from tax_rag.parsing.blocks import Block
from tax_rag.parsing.pdf_pages import read_pages

# "1.", "2.3.", "4)", "а)", "-", "•"
_MARKER = re.compile(r"(?:\d+(?:\.\d+)*[.)]|[а-яіїєґa-z]\)|[-–—•●○*])\s", re.IGNORECASE)
_ENDS_PHRASE = re.compile(r"[.:;,!?]$")

_TITLE_START = re.compile(r"ПРАВИЛА|ІНСТРУКЦІЯ")
_TITLE_LINES = 6


def parse_pdf(source: bytes, doc_id: str) -> list[Block]:
    return build_blocks(read_pages(source), doc_id=doc_id)


def build_blocks(pages: list[str], *, doc_id: str) -> list[Block]:
    """Return paragraphs in reading order.

    A paragraph that continues on the next page makes two blocks, so that every block has
    exactly one page. The path is the title of the document: other pages do not repeat the
    name of the medicine or the sport.
    """
    title = find_title(pages)
    width = _line_width(pages)
    return [
        Block(
            doc_id=doc_id,
            block_id=f"p{page_number}-{number}",
            text=text,
            path=(title,) if title else (),
            page=page_number,
        )
        for page_number, page in enumerate(pages, start=1)
        for number, text in enumerate(join_lines(page.split("\n"), width), start=1)
        if text
    ]


def join_lines(lines: list[str], width: int) -> list[str]:
    """Join the lines of each paragraph. `width` is the length of a full line."""
    paragraphs: list[list[str]] = []
    for line in lines:
        if paragraphs and not _starts_paragraph(line, paragraphs[-1][-1], width):
            paragraphs[-1].append(line)
        else:
            paragraphs.append([line])
    return [" ".join(paragraph) for paragraph in paragraphs]


def _starts_paragraph(line: str, previous: str, width: int) -> bool:
    # If the first word had room on the previous line, the line was ended on purpose.
    ended_early = len(previous) + 1 + len(line.split(" ", 1)[0]) <= width
    phrase_ended = _ENDS_PHRASE.search(previous) is not None
    if _MARKER.match(line):
        return ended_early or phrase_ended
    if line[:1].isdigit():  # "протягом | 2 років"
        return ended_early and phrase_ended
    # Lines in narrow table columns always end early, but a sentence goes on in lower case.
    return ended_early and not line[:1].islower()


def _line_width(pages: list[str]) -> int:
    """Return the length of a full line; the few longest ones are usually tables."""
    lengths = sorted(len(line) for page in pages for line in page.split("\n") if line)
    return lengths[len(lengths) * 9 // 10] if lengths else 0


def find_title(pages: list[str]) -> str:
    """Return the title from the first page, or nothing if it is not certain.

    Every chunk repeats the title, so a wrong one ("ЗАТВЕРДЖУЮ") is worse than none.
    """
    lines = next((page.split("\n") for page in pages if page), [])
    start = next((n for n, line in enumerate(lines) if _TITLE_START.match(line)), None)
    if start is None:
        return ""
    title = [lines[start]]
    for line in lines[start + 1 : start + _TITLE_LINES]:
        if line.endswith((":", ".")) or line[:1].isdigit():
            break
        title.append(line)
    return " ".join(title)
