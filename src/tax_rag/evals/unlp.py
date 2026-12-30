"""Questions of the UNLP 2026 shared task. The file has no license and stays local."""

import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import Field

from tax_rag.chunking.chunks import Chunk
from tax_rag.parsing.blocks import Record

LETTERS = "ABCDEF"
Split = Literal["dev", "test"]


class UnlpQuestion(Record):
    question_id: str
    domain: str
    text: str = Field(min_length=1)
    options: dict[str, str]
    answer: str
    doc_id: str
    page: int = Field(ge=1)
    n_pages: int = Field(ge=1)

    @property
    def text_with_options(self) -> str:
        """Only for the shared task: a real user has no list of possible answers."""
        return "\n".join([self.text, *self.options.values()])

    def is_in_document(self, chunk: Chunk) -> bool:
        return chunk.doc_id == self.doc_id

    def is_on_page(self, chunk: Chunk) -> bool:
        """The right chunk. The task names only the page, so any chunk of it counts."""
        return self.is_in_document(chunk) and chunk.page == self.page


def read_questions(path: Path) -> list[UnlpQuestion]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            UnlpQuestion(
                question_id=row["Question_ID"],
                domain=row["Domain"],
                text=row["Question"].strip(),
                options={letter: row[letter].strip() for letter in LETTERS},
                answer=row["Correct_Answer"],
                doc_id=row["Doc_ID"],
                page=int(row["Page_Num"]),
                n_pages=int(row["N_Pages"]),
            )
            for row in csv.DictReader(file)
        ]


def split_documents(questions: Iterable[UnlpQuestion]) -> dict[str, Split]:
    """Put half of the documents of each domain into dev and half into test.

    All questions about a document go together, so test documents are new for the settings
    chosen on dev. Documents are sorted by the number of questions and taken in pairs; a
    hash of the name decides which one of a pair goes to dev. It is random with respect to
    the content, and always the same.
    """
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for question in questions:
        counts[question.domain][question.doc_id] += 1
    split: dict[str, Split] = {}
    for documents in counts.values():
        ordered = sorted(documents, key=lambda doc: (-documents[doc], _hash(doc)))
        for start in range(0, len(ordered), 2):
            pair = sorted(ordered[start : start + 2], key=_hash)
            split |= dict(zip(pair, ("dev", "test"), strict=False))
    return split


def _hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()
