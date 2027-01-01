"""The answer of a model and its check.

    sources -> model -> ModelAnswer -> check_answer -> Answer

The model only points to a source and copies a quote. Everything that the user sees about
the source, such as its path and date, is taken from the chunk, so it cannot be invented.
"""

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

from tax_rag.chunking.chunks import Chunk
from tax_rag.generation.quotes import find_quote
from tax_rag.generation.sentences import Sentence, Support, check_sentences, drop_marks
from tax_rag.parsing.blocks import Record

REFUSAL = "У наданих документах немає відповіді на це питання."
UNPROVEN = "(не підтверджено)"


# These two classes are the format for the model. It sees the names and the descriptions, and
# would see a docstring too, so they have none.
class Quote(BaseModel):
    source: int = Field(description="Номер джерела")
    text: str = Field(description="Дослівний уривок із тексту цього джерела")


class ModelAnswer(BaseModel):
    # Quotes come first: the model finds the evidence, then answers.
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
    sentences: tuple[Sentence, ...] = ()  # The same text, with the support of each sentence
    citations: tuple[Citation, ...] = ()
    rejected: tuple[str, ...] = ()  # Quotes that are not in their source, for analysis
    refusal: Refusal | None = None

    @property
    def marked_text(self) -> str:
        """The text for the user, with a warning after each sentence without a proof.

        Such a sentence is not removed: it may be an exception from the rule, and without
        it the rest would be wrong and still look proven.
        """
        parts, start = [], 0
        for sentence in self.sentences:
            end = self.text.index(sentence.text, start) + len(sentence.text)
            parts.append(self.text[start:end])
            if sentence.support is not Support.PROVEN:
                parts.append(f" {UNPROVEN}")
            start = end
        return "".join(parts) + self.text[start:]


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
    text, proven = answer.answer.strip(), {c.source for c in citations}
    return Answer(
        text=drop_marks(text, proven),
        sentences=check_sentences(text, proven),
        citations=tuple(citations),
        rejected=tuple(rejected),
    )
