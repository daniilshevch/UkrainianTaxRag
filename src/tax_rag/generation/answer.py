"""The answer of a model and its check.

    sources -> model -> ModelAnswer -> check_answer -> Answer

The model only points to a source and copies a quote. Everything that the user sees about
the source, such as its path and date, is taken from the chunk, so it cannot be invented.
"""

import re
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

from tax_rag.chunking.chunks import Chunk
from tax_rag.generation.quotes import find_quote
from tax_rag.parsing.blocks import Record

REFUSAL = "У наданих документах немає відповіді на це питання."
_MARK = re.compile(r" ?\[(\d+)\]")


class Quote(BaseModel):
    """The descriptions are sent to the model as a part of the format."""

    source: int = Field(description="Номер джерела")
    text: str = Field(description="Дослівний уривок із тексту цього джерела")


class ModelAnswer(BaseModel):
    """What the model returns. Quotes come first: it finds the evidence, then answers."""

    quotes: list[Quote] = Field(description="Уривки, на яких ґрунтується відповідь")
    has_answer: bool = Field(description="Чи є в джерелах відповідь на питання")
    answer: str = Field(description="Відповідь із номерами джерел [1]; порожня, якщо її немає")


class Refusal(StrEnum):
    NO_ANSWER = "no_answer"  # The model says that the sources do not answer the question
    NO_VALID_QUOTE = "no_valid_quote"  # The model answered, but proved nothing


class Citation(Record):
    source: int = Field(ge=1)
    chunk: Chunk
    quote: str  # As it is written in the document


class Answer(Record):
    text: str
    citations: tuple[Citation, ...] = ()
    rejected: tuple[str, ...] = ()  # Quotes that are not in their source, for analysis
    refusal: Refusal | None = None


def check_answer(answer: ModelAnswer, sources: Sequence[Chunk]) -> Answer:
    """Keep the quotes that are really in their sources, or refuse if there are none.

    `sources` are in the order of the prompt. Only `chunk.text` may be quoted: the context
    repeats words from another place of the document.
    """
    citations, rejected = [], []
    for quote in answer.quotes:
        known = 1 <= quote.source <= len(sources)
        found = find_quote(quote.text, sources[quote.source - 1].text) if known else None
        if found is None:
            rejected.append(quote.text)
            continue
        citation = Citation(source=quote.source, chunk=sources[quote.source - 1], quote=found)
        if citation not in citations:
            citations.append(citation)

    refusal = None
    if not answer.has_answer or not answer.answer.strip():
        refusal = Refusal.NO_ANSWER
    elif not citations:
        refusal = Refusal.NO_VALID_QUOTE
    if refusal:
        return Answer(text=REFUSAL, rejected=tuple(rejected), refusal=refusal)
    return Answer(
        text=_drop_marks(answer.answer.strip(), {c.source for c in citations}),
        citations=tuple(citations),
        rejected=tuple(rejected),
    )


def _drop_marks(text: str, proven: set[int]) -> str:
    """Remove marks like [3] if source 3 has no valid quote: they would look like a proof."""
    return _MARK.sub(lambda mark: mark[0] if int(mark[1]) in proven else "", text)
