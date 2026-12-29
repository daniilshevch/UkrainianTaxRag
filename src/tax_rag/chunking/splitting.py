"""Splits a long text into overlapping parts.

Every part is an exact piece of the source text, so it can be quoted.
"""

import re
from bisect import bisect_left

TABLE_CELL = " | "

# A sentence or a list item ends here. A dot after a short word is usually an
# abbreviation ("ст. 5", "куб. метр"), and so is a dot before a small letter or a digit.
_SENTENCE_END = re.compile(r"(?<=;) (?=\S)|(?<=[^\s.]{4}[.!?]) (?=[А-ЯҐЄІЇ\"«])")

Span = tuple[int, int]


def split_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    return [text[start:end] for start, end in split_spans(text, max_chars, overlap_chars)]


def split_spans(text: str, max_chars: int, overlap_chars: int) -> list[Span]:
    """Split at line ends, inside a long line at sentence ends, and only then between words.

    The next part repeats up to `overlap_chars` from the end of the previous one, starting
    with a whole sentence. If the last sentence is longer, nothing is repeated, unless the
    cut is in the middle of a sentence. Table rows are never repeated.
    """
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")
    sentences = [span for line in _lines(text) for span in _sentences(text, line)]
    starts = [start for start, _ in sentences]

    parts: list[Span] = []
    start = end = 0
    for unit_start, unit_end in _units(text, max_chars, overlap_chars):
        if unit_end - start > max_chars and end > start:
            parts.append((start, end))
            earliest = max(end - overlap_chars, unit_end - max_chars, start + 1)
            start = _overlap_start(text, earliest, end, unit_start, starts)
        end = unit_end
    parts.append((start, end))
    return parts


def _units(text: str, max_chars: int, overlap_chars: int) -> list[Span]:
    """Return the largest pieces that should not be cut: lines, sentences or words."""
    units: list[Span] = []
    for line in _lines(text):
        if line[1] - line[0] <= max_chars:
            units.append(line)
            continue
        for sentence in _sentences(text, line):
            if sentence[1] - sentence[0] <= max_chars:
                units.append(sentence)
            else:
                # Leave room for the overlap, otherwise there would be none.
                units += _word_groups(text, sentence, max_chars - overlap_chars)
    return units


def _overlap_start(text: str, earliest: int, end: int, next_start: int, starts: list[int]) -> int:
    last_line = text[text.rfind("\n", 0, end) + 1 : end]
    if TABLE_CELL in last_line:
        return next_start
    index = bisect_left(starts, earliest)
    if index < len(starts) and starts[index] < end:
        return starts[index]
    if next_start in starts:
        return next_start
    space = text.find(" ", max(earliest - 1, 0), end)
    return space + 1 if space >= 0 else next_start


def _lines(text: str) -> list[Span]:
    return [match.span() for match in re.finditer(r"[^\n]+", text)]


def _sentences(text: str, line: Span) -> list[Span]:
    spans = []
    start, end = line
    for match in _SENTENCE_END.finditer(text, start, end):
        spans.append((start, match.start()))
        start = match.end()
    return [*spans, (start, end)]


def _word_groups(text: str, span: Span, max_chars: int) -> list[Span]:
    groups = []
    start, end = span
    while end - start > max_chars:
        cut = text.rfind(" ", start + 1, start + max_chars + 1)
        if cut < 0:  # A single "word" longer than the limit
            groups.append((start, start + max_chars))
            start += max_chars
        else:
            groups.append((start, cut))
            start = cut + 1
    return [*groups, (start, end)]
