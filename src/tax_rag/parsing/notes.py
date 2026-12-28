"""Separates editorial notes `{...}` from the law text and extracts amendments from them."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date

from tax_rag.parsing.blocks import Amendment, ChangeKind, Note
from tax_rag.parsing.rada_html import Paragraph

_NOTE = re.compile(r"\{[^}]*\}?")

_LAW_REF = r"\d+-[IVXLC]+ від \d\d\.\d\d\.\d{4}"

# Only laws introduced by these words changed the text. In "див. пункт 2 розділу II
# Закону № ..." the law is merely mentioned.
# The source is not consistent: list items may lack a comma or "№", and a remark such as
# " - застосовуються з 1 січня 2026 року" may stand between them.
_CHANGE = re.compile(
    r"(?:(?P<reworded>в редакції)|(?:згідно|внесеними) (?:із|з)|на підставі|(?P<nested>внесених))"
    rf" (?:Закон\w* )+(?P<laws>№ {_LAW_REF}"
    rf"(?:(?:,| та| і)? (?:№ )?{_LAW_REF}"
    rf"| - (?:[^;№]|(?<=Закону )№)*(?:,| та| і) № {_LAW_REF})*)"
)

# A law named inside a remark ("див. пункт 1 розділу II Закону № ...") is not a list item.
_LISTED_LAW = re.compile(
    r"(?<!Закону № )\b(?P<law>\d+-[IVXLC]+) від (?P<day>\d\d)\.(?P<month>\d\d)\.(?P<year>\d{4})"
)

_VERB = re.compile(
    r"\b(?P<amended>змінами|зміни|замінено|виключено (?:слов|цифр)\w*)"
    r"|\b(?P<added>доповнено|включено)"
    r"|\b(?P<repealed>виключен[оаі]|втрати\w+ чинність)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class AnnotatedParagraph:
    """A paragraph of the law itself, with the notes that follow it."""

    paragraph: Paragraph
    notes: tuple[Note, ...] = ()


def parse_note(text: str) -> Note:
    """Extract the amendments listed in one note, in the order they are written."""
    # Notes about replaced words quote the old and new wording; the whole note is one change.
    words_only = text.startswith("{У тексті")
    amendments = []
    kind = ChangeKind.AMENDED
    position = 0
    for change in _CHANGE.finditer(text):
        for verb in _VERB.finditer(text, position, change.start()):
            kind = ChangeKind(verb.lastgroup)
        if change["reworded"]:
            kind = ChangeKind.REWORDED
        elif change["nested"] or words_only:
            kind = ChangeKind.AMENDED
        for law in _LISTED_LAW.finditer(change["laws"]):
            law_date = date(int(law["year"]), int(law["month"]), int(law["day"]))
            amendments.append(Amendment(kind=kind, law=law["law"], law_date=law_date))
        position = change.end()
    return Note(text=text, amendments=tuple(amendments))


def separate_notes(paragraphs: Iterable[Paragraph]) -> list[AnnotatedParagraph]:
    """Remove notes from the text and attach them to the paragraph they follow.

    A note written before any text is attached to the first paragraph.
    """
    result: list[AnnotatedParagraph] = []
    leading: tuple[Note, ...] = ()
    for paragraph in _join_multi_paragraph_notes(list(paragraphs)):
        notes = tuple(parse_note(match[0]) for match in _NOTE.finditer(paragraph.text))
        text = " ".join(_NOTE.sub(" ", paragraph.text).split())
        if text:
            result.append(AnnotatedParagraph(replace(paragraph, text=text), leading + notes))
            leading = ()
        elif result:
            result[-1] = replace(result[-1], notes=result[-1].notes + notes)
        else:
            leading += notes
    return result


def _join_multi_paragraph_notes(paragraphs: Sequence[Paragraph]) -> Iterable[Paragraph]:
    """Merge the paragraphs of a note that is closed further on.

    One note in the Tax Code (article 267) is never closed. Counting braces would treat
    the rest of the code as a note, so an open note continues only if the next brace
    closes it. Otherwise it ends with its own paragraph.
    """
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        index += 1
        if paragraph.text.rfind("{") > paragraph.text.rfind("}"):
            end = _closing_paragraph(paragraphs, index)
            if end is not None:
                parts = [paragraph.text, *(p.text for p in paragraphs[index : end + 1])]
                paragraph = replace(paragraph, text=" ".join(parts))
                index = end + 1
        yield paragraph


def _closing_paragraph(paragraphs: Sequence[Paragraph], start: int) -> int | None:
    for index in range(start, len(paragraphs)):
        brace = re.search(r"[{}]", paragraphs[index].text)
        if brace:
            return index if brace[0] == "}" else None
    return None
