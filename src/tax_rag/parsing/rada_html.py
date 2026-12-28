"""Reads the HTML of a law from the Verkhovna Rada API into plain paragraphs."""

from dataclasses import dataclass

from lxml import html

from tax_rag.parsing.normalize import normalize_text


@dataclass(frozen=True, slots=True)
class Paragraph:
    text: str
    anchor: str | None = None
    table: int | None = None  # Index of the table within the document
    row: int | None = None  # Index of the row within the table


def read_paragraphs(source: bytes) -> list[Paragraph]:
    """Return non-empty paragraphs in document order.

    The markup has no structure beyond <p>, so levels such as articles and points
    are not detected here.
    """
    parser = html.HTMLParser(encoding="utf-8", huge_tree=True)
    containers = html.document_fromstring(source, parser=parser).xpath('//div[@id="article"]')
    if not containers:
        raise ValueError('No <div id="article">: this is not a law page from the Rada API')
    article = containers[0]

    rows = {
        row: (table_index, row_index)
        for table_index, table in enumerate(article.iter("table"))
        for row_index, row in enumerate(table.iter("tr"))
    }

    paragraphs = []
    for element in article.iter("p"):
        # itertext() ignores <br>, so words around it could stick together.
        for line_break in element.iter("br"):
            line_break.tail = " " + (line_break.tail or "")
        text = normalize_text("".join(element.itertext()))
        if not text:
            continue
        table, row = rows.get(next(element.iterancestors("tr"), None), (None, None))
        anchor = next(iter(element.xpath(".//a/@name")), None)
        paragraphs.append(Paragraph(text, str(anchor) if anchor else None, table, row))
    return paragraphs
