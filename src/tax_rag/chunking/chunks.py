"""The chunk format and the settings that define how chunks are made."""

from collections.abc import Sequence
from datetime import date
from itertools import takewhile
from typing import Self

from pydantic import Field, model_validator

from tax_rag.parsing.blocks import Block, Record


class ChunkingConfig(Record):
    """Sizes are in characters, so that chunks stay the same when the model changes."""

    max_chars: int = Field(default=2000, gt=0)
    overlap_chars: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def _overlap_is_smaller_than_chunk(self) -> Self:
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self

    @property
    def intro_chars(self) -> int:
        """The longest line copied from a parent into the context.

        It grows with the limit, otherwise small chunks would be mostly context.
        """
        return self.max_chars * 15 // 100

    @property
    def name(self) -> str:
        """A short name for files and result tables: chunks of different configs never mix."""
        return f"tree-{self.max_chars}-{self.overlap_chars}"


class Chunk(Record):
    """One or more neighbouring blocks, or a part of a long block.

    `context` and `text` are separate on purpose: search uses both, but only `text` is
    the wording of the law at this place, so only `text` may be quoted in an answer.
    """

    chunk_id: str
    doc_id: str
    block_ids: tuple[str, ...] = Field(min_length=1)  # Source blocks, in document order
    context: str  # Path, article title and the introductory line of the point
    text: str = Field(min_length=1)

    # Position shared by all source blocks
    path: tuple[str, ...]
    section: str | None = None
    chapter: str | None = None
    subsection: str | None = None
    article: str | None = None
    point: str | None = None
    subpoints: tuple[str, ...] = ()
    page: int | None = None

    anchor: str | None = None  # Of the first source block
    revision_date: date | None = None
    last_amended_by: str | None = None
    last_amended_date: date | None = None

    @property
    def search_text(self) -> str:
        """The text for embeddings, BM25 and the reranker."""
        return f"{self.context}\n{self.text}" if self.context else self.text

    @property
    def char_len(self) -> int:
        """The size that the model receives, context included."""
        return len(self.search_text)

    @classmethod
    def from_blocks(
        cls, blocks: Sequence[Block], *, context: str, text: str | None = None, part: int = 0
    ) -> Self:
        """Build a chunk and derive its metadata from the source blocks.

        `text` is given only for a part of a long block; `part` is its number.
        """
        first = blocks[0]
        amendments = [b.last_amendment for b in blocks if b.last_amendment]
        latest = max(amendments, key=lambda a: a.law_date, default=None)
        revision = f"@{first.revision_date}" if first.revision_date else ""
        return cls(
            chunk_id=f"{first.doc_id}{revision}#{first.block_id}.{part}",
            doc_id=first.doc_id,
            block_ids=tuple(b.block_id for b in blocks),
            context=context,
            text="\n".join(b.text for b in blocks) if text is None else text,
            path=_common_prefix([b.path for b in blocks]),
            section=_shared([b.section for b in blocks]),
            chapter=_shared([b.chapter for b in blocks]),
            subsection=_shared([b.subsection for b in blocks]),
            article=_shared([b.article for b in blocks]),
            point=_shared([b.point for b in blocks]),
            subpoints=_common_prefix([b.subpoints for b in blocks]),
            page=first.page,
            anchor=first.anchor,
            revision_date=first.revision_date,
            last_amended_by=latest.law if latest else None,
            last_amended_date=latest.law_date if latest else None,
        )


def _shared(values: Sequence[str | None]) -> str | None:
    """Return the value if it is the same everywhere."""
    return values[0] if len(set(values)) == 1 else None


def _common_prefix(paths: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    levels = takewhile(lambda level: len(set(level)) == 1, zip(*paths, strict=False))
    return tuple(level[0] for level in levels)
