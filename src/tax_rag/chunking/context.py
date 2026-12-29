"""Finds what a chunk needs from the text before it. Used for laws and for PDF files."""

import re
from collections.abc import Sequence

# "До 31 грудня 2020 року включно норми ... застосовуються в такій редакції:"
_QUOTED_WORDING = re.compile(r"редакції:$")
_QUOTE_END = re.compile(r"[\"»”][.;]?$")


def intro_lines(lines: list[str], max_chars: int) -> list[str]:
    """Return the lines without which the text after `lines` could be misunderstood.

    They are the first line, which names the topic; the line that introduces a quoted
    wording, until the quote ends; and the phrase before a list, until the list ends.
    """
    wording = None
    for number, line in enumerate(lines):
        if _QUOTED_WORDING.search(line):
            wording = number
        elif _QUOTE_END.search(line):
            wording = None
    needed = sorted({0, wording, open_list(lines)} - {None})
    return [shorten(lines[number], max_chars) for number in needed]


def open_list(lines: Sequence[str]) -> int | None:
    """Return the number of the phrase before a list if the list has not ended yet."""
    phrase = None
    for number, line in enumerate(lines):
        if line.endswith(":"):
            phrase = number
        elif not line.endswith((";", ",")):
            phrase = None
    return phrase


def shorten(line: str, max_chars: int) -> str:
    """Cut the middle of a long line: the start names the topic, the end introduces the list."""
    if len(line) <= max_chars:
        return line
    head = line[: max_chars * 2 // 3].rsplit(" ", 1)[0]
    tail = line[-max_chars // 3 :].split(" ", 1)[-1]
    return f"{head} … {tail}"
