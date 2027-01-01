"""Assigns every paragraph of a law to its section, article and point.

The source marks levels only in the text, so the builder reads paragraphs in order and
keeps a stack of open levels, like nested folders. A new number closes the levels it
does not belong to. The number alone is not enough: point 16-1 of the transitional
provisions contains subpoints numbered 1.1 and 1.2.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from enum import IntEnum, auto

from tax_rag.parsing.blocks import Block, ChangeKind, Note
from tax_rag.parsing.notes import AnnotatedParagraph
from tax_rag.parsing.rada_html import Paragraph


class Level(IntEnum):
    SECTION = auto()  # РОЗДІЛ XIV
    CHAPTER = auto()  # ГЛАВА 1
    SUBSECTION = auto()  # Підрозділ 10
    ARTICLE = auto()  # Стаття 291
    # Levels below may nest in any order.
    NUMBER = auto()  # 291.4.
    NUMBERED_ITEM = auto()  # 1)
    LETTERED_ITEM = auto()  # а)


_N = r"\d+(?:-\d+)?"
_HEADINGS = {
    Level.SECTION: re.compile(r"(?:РОЗДІЛ|Розділ) ([IVXLC]+(?:-\d+)?)\b"),
    Level.CHAPTER: re.compile(rf"ГЛАВА ({_N})\b"),
    Level.SUBSECTION: re.compile(rf"Підрозділ ({_N})\."),
    Level.ARTICLE: re.compile(rf"Стаття ({_N})\."),
}
_NUMBER = re.compile(rf"({_N}(?:\.{_N})*)(\.?)(?= |$)")
_NUMBERED_ITEM = re.compile(rf"({_N}(?:\.{_N})*)\)")
_LETTERED_ITEM = re.compile(r"([а-яґєіїae](?:-\d+)?)\)")
_LATIN_TO_CYRILLIC = str.maketrans("ae", "ае")

_REPEALED = re.compile(r"виключен[оаі]|втрати\w+ чинність", re.IGNORECASE)

# "Підпункт 1 пункту 291.4 статті 291", "Підпункт "б" ...", "Розділ XIV"
_NOTE_TARGET = re.compile(
    r"\b(?P<kind>підрозділ|розділ|глав|статт|підпункт|пункт)\w* "
    rf"(?:\"(?P<letter>[а-яґєії])\"|(?P<number>{_N}(?:\.{_N})*|[IVXLC]+(?:-\d+)?)\b)",
    re.IGNORECASE,
)
_NOTE_LEVELS = {
    "розділ": {Level.SECTION},
    "глав": {Level.CHAPTER},
    "підрозділ": {Level.SUBSECTION},
    "статт": {Level.ARTICLE},
    "пункт": {Level.NUMBER, Level.NUMBERED_ITEM},
    "підпункт": {Level.NUMBER, Level.NUMBERED_ITEM, Level.LETTERED_ITEM},
}


@dataclass(slots=True, eq=False)
class _Node:
    """An open level and the block that is being filled for it."""

    level: Level | None  # None for text outside the structure, such as the preamble
    number: str
    block_id: str
    anchor: str | None
    marker: str  # The number as written, to tell an empty point from one with text
    ancestors: tuple["_Node", ...]
    lines: list[str] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    has_children: bool = False
    last_cell: tuple[int, int, int] | None = None

    @property
    def label(self) -> str:
        match self.level:
            case Level.SECTION:
                return f"Розділ {self.number}"
            case Level.CHAPTER:
                return f"Глава {self.number}"
            case Level.SUBSECTION:
                return f"Підрозділ {self.number}"
            case Level.ARTICLE:
                return f"Ст. {self.number}"
            case Level.LETTERED_ITEM:
                return f'пп. "{self.number}"'
        if self.is_part:
            return f"ч. {self.number}"
        points = [node for node in self.ancestors if node.level >= Level.NUMBER]
        if not points or (len(points) == 1 and points[0].is_part):
            return f"п. {self.number}"
        return f"пп. {self.number}"

    @property
    def is_part(self) -> bool:
        """Is it a part of an article ("частина"), the first level in ordinary laws?

        Lawyers write "п. 4 ч. 1 ст. 4" for them. A point of the Tax Code repeats the number
        of its article ("291.4"), and a part has only its own ("1"). Sections without
        articles have points.
        """
        parent = self.ancestors[-1] if self.ancestors else None
        return (
            self.level is Level.NUMBER
            and parent is not None
            and parent.level is Level.ARTICLE
            and "." not in self.number
        )

    def add(self, paragraph: Paragraph) -> None:
        """Append a paragraph; table cells of one row form one line: "a | b"."""
        if paragraph.table is None:
            self.lines.append(paragraph.text)
            self.last_cell = None
            return
        cell = (paragraph.table, paragraph.row, paragraph.cell)
        if self.last_cell is None or self.last_cell[:2] != cell[:2]:
            self.lines.append(" | " * cell[2] + paragraph.text)
        elif self.last_cell == cell:
            self.lines[-1] += " " + paragraph.text
        else:
            self.lines[-1] += " | " * (cell[2] - self.last_cell[2]) + paragraph.text
        self.last_cell = cell


def build_blocks(
    paragraphs: Iterable[AnnotatedParagraph],
    *,
    doc_id: str,
    title: str,
    revision_date: date | None = None,
) -> list[Block]:
    """Group paragraphs into blocks, one per heading, point or list item.

    `title` is the short document name that starts every path, for example "ПКУ".
    """
    nodes: list[_Node] = []
    stack: list[_Node] = []
    for index, item in enumerate(paragraphs):
        paragraph = item.paragraph
        found = None if paragraph.table is not None else _find_level(paragraph.text, stack)
        is_signature = paragraph.table is not None and paragraph.text == "Президент України"
        if found or is_signature or not nodes:
            if found:
                level, number, marker, stack = found
            else:
                level, number, marker, stack = None, "", "", []
            node = _Node(
                level=level,
                number=number,
                block_id=paragraph.anchor or f"p{index}",
                anchor=paragraph.anchor,
                marker=marker,
                ancestors=tuple(stack),
            )
            if stack:
                stack[-1].has_children = True
            nodes.append(node)
            stack = [*stack, node] if found else []
        nodes[-1].add(paragraph)
        for note in item.notes:
            _find_note_target(note, stack, nodes[-1], nodes[0]).notes.append(note)
    return [_to_block(node, doc_id, title, revision_date) for node in nodes]


def _find_level(text: str, stack: list[_Node]) -> tuple[Level, str, str, list[_Node]] | None:
    """Return the level, number and marker that start the text, and the levels left open."""
    for level, pattern in _HEADINGS.items():
        if match := pattern.match(text):
            parents = [node for node in stack if node.level < level]
            return level, match[1], match[0], parents
    if (match := _NUMBER.match(text)) and (
        parents := _parents_of_number(match[1], bool(match[2]), stack)
    ) is not None:
        return Level.NUMBER, match[1], match[0], parents
    if match := _NUMBERED_ITEM.match(text):
        parents = _parents_of_item(match[1], Level.NUMBERED_ITEM, stack)
        return Level.NUMBERED_ITEM, match[1], match[0], parents
    if match := _LETTERED_ITEM.match(text):
        number = match[1].translate(_LATIN_TO_CYRILLIC)
        return Level.LETTERED_ITEM, number, match[0], _parents_of_item(number, None, stack)
    return None


def _parents_of_number(number: str, has_dot: bool, stack: list[_Node]) -> list[_Node] | None:
    # 291.4.1 belongs to 291.4, or to article 291 if there is no such point.
    for index in range(len(stack) - 1, -1, -1):
        node = stack[index]
        if node.level in (Level.ARTICLE, Level.NUMBER) and number.startswith(node.number + "."):
            return stack[: index + 1]
    if not has_dot:
        # The final dot is sometimes missing, but then only a matching parent proves
        # that this is a point and not a sentence that starts with a number.
        return None
    first_number = next((i for i, n in enumerate(stack) if n.level >= Level.NUMBER), len(stack))
    if "." not in number:
        return stack[:first_number]
    # A foreign number, such as 1.2 inside point 16-1: next to 1.1, or right under the point.
    group = number.rpartition(".")[0]
    for index, node in enumerate(stack):
        if node.level is Level.NUMBER and node.number.rpartition(".")[0] == group:
            return stack[:index]
    return stack[: first_number + 1]


def _parents_of_item(number: str, level: Level | None, stack: list[_Node]) -> list[_Node]:
    level = level or Level.LETTERED_ITEM
    if "." in number:
        # Items such as "2.1)" belong to item "2)" or point "2."
        for index in range(len(stack) - 1, -1, -1):
            if stack[index].level >= Level.NUMBER and number.startswith(stack[index].number + "."):
                return stack[: index + 1]
    # An open list of the same kind continues; otherwise a new list starts inside.
    for index, node in enumerate(stack):
        if node.level is level:
            return stack[:index]
    return stack


def _find_note_target(note: Note, stack: list[_Node], current: _Node, document: _Node) -> _Node:
    """Find the open level that the note is about.

    A note follows the last paragraph of its target, so "{Стаття 39 із змінами ...}" comes
    after the last point of the article. If the target itself is gone ("{Підпункт 5 пункту
    291.4 ... виключено}"), the note belongs to the nearest level that still exists.
    """
    subject = re.split(r" (?:згідно|в редакції|із змінами|на підставі)\b|№", note.text)[0]
    whole, _, added = re.sub(r"\bвключено\b", "доповнено", subject).partition("доповнено")
    targets = [
        (_NOTE_LEVELS[match["kind"].lower()], match["letter"] or match["number"])
        for part in (added, whole)
        for match in _NOTE_TARGET.finditer(part)
    ]
    for levels, number in targets:
        for node in reversed(stack):
            if node.level in levels and node.number == number:
                return node
        for node in reversed(stack):
            if node.level in (Level.ARTICLE, Level.NUMBER) and number.startswith(node.number + "."):
                return node
    for levels, _ in targets:
        if max(levels) <= Level.ARTICLE:  # A whole article or section is gone
            parents = [node for node in stack if node.level < min(levels)]
            return parents[-1] if parents else document
    return current


def _is_repealed(node: _Node) -> bool:
    """A point is repealed only if nothing but its number is left."""
    if node.has_children or len(node.lines) != 1:
        return False
    rest = node.lines[0][len(node.marker) :].strip(" .;")
    if rest:
        return _REPEALED.fullmatch(rest) is not None
    return any(
        _REPEALED.search(note.text) or any(a.kind is ChangeKind.REPEALED for a in note.amendments)
        for note in node.notes
    )


def _to_block(node: _Node, doc_id: str, title: str, revision_date: date | None) -> Block:
    levels = (*node.ancestors, node) if node.level else ()
    numbers = {n.level: n.number for n in levels if n.level < Level.NUMBER}
    points = [n.number for n in levels if n.level >= Level.NUMBER]
    return Block(
        doc_id=doc_id,
        block_id=node.block_id,
        text="\n".join(node.lines),
        path=(title, *(n.label for n in levels)),
        section=numbers.get(Level.SECTION),
        chapter=numbers.get(Level.CHAPTER),
        subsection=numbers.get(Level.SUBSECTION),
        article=numbers.get(Level.ARTICLE),
        point=points[0] if points else None,
        subpoints=tuple(points[1:]),
        anchor=node.anchor,
        revision_date=revision_date,
        repealed=_is_repealed(node),
        notes=tuple(node.notes),
    )
