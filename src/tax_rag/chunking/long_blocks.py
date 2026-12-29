"""Splits a block that is longer than the limit into several chunks."""

from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.context import intro_lines, shorten
from tax_rag.chunking.splitting import TABLE_CELL, split_spans
from tax_rag.parsing.blocks import Block


def split_long(chunk: Chunk, block: Block, config: ChunkingConfig) -> list[Chunk]:
    """Split a chunk over the limit. Such a chunk always consists of one block."""
    if chunk.char_len <= config.max_chars:
        return [chunk]
    header = _table_header(block.text, config.intro_chars)
    room = config.max_chars - len(chunk.context) - 1
    smallest_room = config.max_chars // 4  # A long context must still leave room for the text
    while True:
        room = max(room, smallest_room)
        spans = split_spans(block.text, room, min(config.overlap_chars, room // 2))
        parts = [
            Chunk.from_blocks(
                [block],
                context=_part_context(chunk.context, block.text, start, header, config),
                text=block.text[start:end],
                part=number,
            )
            for number, (start, end) in enumerate(spans)
        ]
        excess = max(part.char_len for part in parts) - config.max_chars
        if excess <= 0 or room == smallest_room:
            return parts
        room -= excess


def _part_context(
    context: str, text: str, start: int, table_header: str, config: ChunkingConfig
) -> str:
    """Add what the part needs from the text before it."""
    if start == 0:
        return context
    lines_before = text[:start].split("\n")[:-1]
    first_line = text.split("\n", 1)[0]
    lines = [context, *intro_lines(lines_before or [first_line], config.intro_chars)]
    if TABLE_CELL in text[start:].split("\n", 1)[0]:
        lines.append(table_header)
    return "\n".join(lines)


def _table_header(text: str, max_chars: int) -> str:
    """Return the first row of the table, and the second one if it refines the columns.

    A second row with fewer cells is usually a part of the header: "Ставка" is divided
    into "одиниця виміру | ставка".
    """
    rows = [line for line in text.split("\n") if TABLE_CELL in line][:2]
    if len(rows) == 2 and rows[1].count(TABLE_CELL) >= rows[0].count(TABLE_CELL):
        rows.pop()
    return "\n".join(shorten(row, max_chars) for row in rows)
