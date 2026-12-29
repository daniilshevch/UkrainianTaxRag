"""Finds the point of a law that changes other laws.

It quotes their new wording, and the quoted numbers look like points of this law: article
212-1 of the Criminal Code becomes "Розділ VIII › п. 1". Such text must not be cited.
"""

import re
from collections.abc import Sequence

from tax_rag.parsing.blocks import Block

_CHANGES_OTHER_LAWS = re.compile(
    r"\S+ Внести (?:такі )?зміни до (?:таких |деяких )?(?:законодавчих актів|законів)"
)


def separate_other_laws(blocks: Sequence[Block]) -> tuple[list[Block], list[Block]]:
    """Return the blocks of the law itself and the blocks with changes to other laws.

    The changes last until the next point by number or until the end of the section: quoted
    points start again from 1, so they do not look like the next one.
    """
    own: list[Block] = []
    changes: list[Block] = []
    start: Block | None = None
    for block in blocks:
        if start and _is_after(block, start):
            start = None
        if start is None and _starts_changes(block):
            start = block
        (own if start is None else changes).append(block)
    return own, changes


def _starts_changes(block: Block) -> bool:
    is_top_point = block.point is not None and block.point.isdigit() and not block.subpoints
    return is_top_point and _CHANGES_OTHER_LAWS.match(block.text) is not None


def _is_after(block: Block, start: Block) -> bool:
    next_number = str(int(start.point or 0) + 1)
    return block.section != start.section or (block.point == next_number and not block.subpoints)
