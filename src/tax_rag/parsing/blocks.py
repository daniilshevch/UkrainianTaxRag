"""The common output format of all parsers."""

from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    # Parsers build records once; a misspelled field name must fail, not vanish.
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChangeKind(StrEnum):
    AMENDED = "amended"  # із змінами
    REWORDED = "reworded"  # в редакції
    ADDED = "added"  # доповнено
    REPEALED = "repealed"  # виключено


class Amendment(Record):
    """One change made by one law."""

    kind: ChangeKind
    law: str  # "71-VIII"
    law_date: date


class Note(Record):
    """An editorial note `{...}`. The text is kept even if no amendment was recognized."""

    text: str = Field(min_length=1)
    amendments: tuple[Amendment, ...] = ()


class Block(Record):
    """The smallest addressable piece of a document: a numbered point, a heading or a page part.

    Fields that do not apply to a document type stay None: a PDF page has no article,
    and the Tax Code has no page.
    """

    doc_id: str
    block_id: str  # Unique within a document. Point numbers are not: some repeat.
    text: str = Field(min_length=1)
    path: tuple[str, ...] = ()  # Human-readable labels, from the outermost level

    # Position in a law
    section: str | None = None  # Розділ: "XIV"
    chapter: str | None = None  # Глава: "1"
    subsection: str | None = None  # Підрозділ, only in Section XX: "10"
    article: str | None = None  # "39-1"
    point: str | None = None  # "291.4"
    subpoints: tuple[str, ...] = ()  # Levels below the point: ("4", "б")
    anchor: str | None = None  # Link target on the official site: "n6951"
    revision_date: date | None = None
    repealed: bool = False
    notes: tuple[Note, ...] = ()

    # Position in a PDF
    page: int | None = Field(default=None, ge=1)

    @property
    def last_amendment(self) -> Amendment | None:
        """The most recent change by law date; for equal dates, the one listed last."""
        amendments = [a for note in self.notes for a in note.amendments]
        return max(reversed(amendments), key=lambda a: a.law_date, default=None)


def write_records(records: Iterable[Record], path: Path) -> None:
    """Save records as JSON Lines: one record per line, without empty fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(record.model_dump_json(exclude_defaults=True) + "\n")


def read_records[T: Record](record_type: type[T], path: Path) -> list[T]:
    with path.open(encoding="utf-8") as file:
        return [record_type.model_validate_json(line) for line in file]


def write_blocks(blocks: Iterable[Block], path: Path) -> None:
    write_records(blocks, path)


def read_blocks(path: Path) -> list[Block]:
    return read_records(Block, path)
