"""The full path from the HTML of a law to its blocks, with a check that no text is lost."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime

from lxml import html

from tax_rag.parsing.blocks import Block
from tax_rag.parsing.notes import separate_notes
from tax_rag.parsing.rada_html import read_paragraphs
from tax_rag.parsing.structure import build_blocks

# The first element of every path, by document number.
SHORT_TITLES = {"2755-17": "ПКУ", "2464-17": "Закон про ЄСВ"}


class LostTextError(RuntimeError):
    """The blocks do not contain exactly the text of the source."""


@dataclass(frozen=True, slots=True)
class ParsedLaw:
    doc_id: str
    revision_date: date
    blocks: list[Block]


def parse_law(source: bytes) -> ParsedLaw:
    """Parse a law page from the Rada API."""
    document = html.document_fromstring(
        source, parser=html.HTMLParser(encoding="utf-8", huge_tree=True)
    )
    doc_id = _meta(document, "Nreg")
    revision_date = parsedate_to_datetime(_meta(document, "DocumentDate")).date()
    blocks = build_blocks(
        separate_notes(read_paragraphs(source)),
        doc_id=doc_id,
        title=SHORT_TITLES.get(doc_id, doc_id),
        revision_date=revision_date,
    )
    check_nothing_lost(document.get_element_by_id("article").text_content(), blocks)
    return ParsedLaw(doc_id, revision_date, blocks)


def check_nothing_lost(source_text: str, blocks: Iterable[Block]) -> None:
    """Compare characters, because notes move away from their place in the text.

    Spaces are ignored: normalization changes them. So is "|", which separates table cells.
    """
    expected = _count_characters([source_text])
    actual = _count_characters(
        part for block in blocks for part in (block.text, *(note.text for note in block.notes))
    )
    if expected != actual:
        lost, extra = expected - actual, actual - expected
        raise LostTextError(
            f"Characters lost: {lost.total()}, added: {extra.total()}. "
            f"Most common lost: {lost.most_common(5)}, added: {extra.most_common(5)}"
        )


def _count_characters(texts: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(re.sub(r"[\s|]+", "", text))
    return counts


def _meta(document: html.HtmlElement, name: str) -> str:
    values = document.xpath("//meta[@name=$name]/@content", name=name)
    if not values:
        raise ValueError(f'No <meta name="{name}">: this is not a law page from the Rada API')
    return str(values[0])
