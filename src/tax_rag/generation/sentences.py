"""Splits an answer into sentences and finds those that nothing proves."""

import re
from collections.abc import Set
from enum import StrEnum

from tax_rag.parsing.blocks import Record

MARK = re.compile(r" ?\[(\d+)\]")
# A sentence ends with a sign, and the marks may stand before or after it: "3% [1]." or
# "3%. [1]". The next one starts with a capital letter, so "ст. 291" and "3 млн. грн" stay
# whole. Items of a list are on separate lines.
_END = re.compile(
    r"""(?:(?<=[.!?])|(?<=[.!?]["»”)]))((?:\ ?\[\d+\])*)\s+(?=["«“(]?[А-ЯҐЄІЇA-Z])""", re.VERBOSE
)
# These stand before a name, so a capital letter after them does not start a sentence.
_ABBREVIATION = re.compile(r"(?:^|[\s(«\"])(?:ст|п|пп|ч|абз|розд|підрозд|гл|ім|м)\.$", re.I)


class Support(StrEnum):
    PROVEN = "proven"  # At least one of its marks has a valid quote
    FAILED = "failed"  # It has marks, but no quote for them is valid
    UNMARKED = "unmarked"  # The model named no source


class Sentence(Record):
    text: str  # Without the marks that are not proven
    support: Support


def check_sentences(answer: str, proven: Set[int]) -> tuple[Sentence, ...]:
    """Say for each sentence whether a source with a valid quote stands behind it.

    `proven` are the numbers of such sources.
    """
    return tuple(_check(part, proven) for part in split_sentences(answer))


def split_sentences(text: str) -> list[str]:
    sentences = []
    for line in filter(None, map(str.strip, text.splitlines())):
        start = 0
        for end in _END.finditer(line):
            if _ABBREVIATION.search(line[: end.start()]):
                continue
            sentences.append(line[start : end.end(1)].strip())
            start = end.end()
        sentences.append(line[start:].strip())
    return [s for s in sentences if any(c.isalnum() for c in MARK.sub("", s))]


def drop_marks(text: str, proven: Set[int]) -> str:
    """Remove marks like [3] if source 3 has no valid quote: they would look like a proof."""
    return MARK.sub(lambda mark: mark[0] if int(mark[1]) in proven else "", text)


def _check(sentence: str, proven: Set[int]) -> Sentence:
    marks = {int(number) for number in MARK.findall(sentence)}
    if marks & proven:
        support = Support.PROVEN
    else:
        support = Support.FAILED if marks else Support.UNMARKED
    return Sentence(text=drop_marks(sentence, proven), support=support)
