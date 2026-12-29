"""Groups the blocks of a law into chunks along the tree of points.

A point that fits into the limit with everything inside it stays whole. Otherwise it is
divided between its subpoints, and small neighbours are packed together. A single long
block is split into overlapping parts. Different points are never merged, so a chunk
always cites one point.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.splitting import TABLE_CELL, split_spans
from tax_rag.parsing.blocks import Block

# "До 31 грудня 2020 року включно норми ... застосовуються в такій редакції:"
_QUOTED_WORDING = re.compile(r"редакції:$")
_QUOTE_END = re.compile(r"[\"»”][.;]?$")


@dataclass(slots=True, eq=False)
class _Node:
    block: Block
    children: list["_Node"] = field(default_factory=list)

    def blocks_in_force(self) -> list[Block]:
        own = [] if self.block.repealed else [self.block]
        return own + [block for child in self.children for block in child.blocks_in_force()]


def chunk_law(blocks: Sequence[Block], config: ChunkingConfig) -> list[Chunk]:
    """Return chunks in document order.

    Repealed blocks, the preamble and the signature are left out. Headings and
    introductory phrases become a part of the context.
    """
    by_id = {block.block_id: block for block in blocks}
    chunks: list[Chunk] = []
    titles: dict[tuple[str, ...], str] = {}
    for node in _build_trees(blocks):
        block = node.block
        if block.point is not None:
            title = _nearest_title(block.path, titles)
            chunks.extend(_split(node, title, [], config))
        elif len(block.path) > 1:
            titles[block.path] = block.text.split("\n")[0]
            if "\n" in block.text:  # An article without numbered points
                chunks.append(_make_chunk([block], "", [], config))
    return [
        part for chunk in chunks for part in _split_long(chunk, by_id[chunk.block_ids[0]], config)
    ]


def _build_trees(blocks: Iterable[Block]) -> list[_Node]:
    """Return headings and top-level points; subpoints are inside their points."""
    roots: list[_Node] = []
    open_nodes: list[_Node] = []
    for block in blocks:
        node = _Node(block)
        while open_nodes and not _is_inside(block, open_nodes[-1].block):
            open_nodes.pop()
        (open_nodes[-1].children if open_nodes else roots).append(node)
        if block.point is not None:
            open_nodes.append(node)
    return roots


def _is_inside(block: Block, parent: Block) -> bool:
    depth = len(parent.path)
    return len(block.path) > depth and block.path[:depth] == parent.path


def _split(
    node: _Node, title: str, ancestors: list[Block], config: ChunkingConfig
) -> Iterator[Chunk]:
    blocks = node.blocks_in_force()
    if not blocks:
        return
    whole = _make_chunk(blocks, title, ancestors, config)
    if whole.char_len <= config.max_chars or not node.children:
        yield whole
        return

    # The text of the point itself goes first and is packed with its first subpoints.
    # Later chunks do not contain it, so they repeat its introductory line in the context.
    inside = [*ancestors, node.block]
    current = None if node.block.repealed else _make_chunk([node.block], title, ancestors, config)
    packed = [] if node.block.repealed else [node.block]
    context_blocks = ancestors
    for child in node.children:
        added = child.blocks_in_force()
        if not added:
            continue
        if current:
            extended = _make_chunk(packed + added, title, context_blocks, config)
            if extended.char_len <= config.max_chars:
                current, packed = extended, packed + added
                continue
            if packed != [node.block] or not _is_only_intro(node.block, config):
                yield current
        current, packed, context_blocks = _make_chunk(added, title, inside, config), added, inside
        if current.char_len > config.max_chars:
            yield from _split(child, title, inside, config)
            current, packed = None, []
    if current:
        yield current


def _split_long(chunk: Chunk, block: Block, config: ChunkingConfig) -> list[Chunk]:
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
    lines = [context, *_intro_lines(lines_before or [first_line], config.intro_chars)]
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
    return "\n".join(_shorten(row, max_chars) for row in rows)


def _make_chunk(
    blocks: list[Block], title: str, ancestors: list[Block], config: ChunkingConfig
) -> Chunk:
    chunk = Chunk.from_blocks(blocks, context="")
    limit = config.intro_chars
    intros = [_intro(block, limit) for block in ancestors]
    lines = [" › ".join(chunk.path), _shorten(title, limit), *intros]
    return chunk.model_copy(update={"context": "\n".join(line for line in lines if line)})


def _nearest_title(path: tuple[str, ...], titles: dict[tuple[str, ...], str]) -> str:
    """Return the title of the article, or of the subsection where there are no articles."""
    for depth in range(len(path) - 1, 0, -1):
        if path[:depth] in titles:
            return titles[path[:depth]]
    return ""


def _intro(block: Block, max_chars: int) -> str:
    """Return what a subpoint needs from its parent."""
    return "\n".join(_intro_lines(block.text.split("\n"), max_chars))


def _intro_lines(lines: list[str], max_chars: int) -> list[str]:
    """Return the lines without which the text after `lines` could be misunderstood.

    They are the first line, which names the topic; the line that introduces a quoted
    wording, until the quote ends; and the phrase before a list, until the list ends.
    """
    wording = phrase = None
    for number, line in enumerate(lines):
        if _QUOTED_WORDING.search(line):
            wording = number
        elif _QUOTE_END.search(line):
            wording = None
        if line.endswith(":"):
            phrase = number
        elif not line.endswith((";", ",")):
            phrase = None
    needed = sorted({0, wording, phrase} - {None})
    return [_shorten(lines[number], max_chars) for number in needed]


def _is_only_intro(block: Block, config: ChunkingConfig) -> bool:
    """Tell if the block is a phrase or title that every subpoint repeats in its context.

    Alone it looks like a good match for a question but holds no answer:
    "291.5. Не можуть бути платниками єдиного податку першої - третьої груп:".
    """
    return _intro(block, config.intro_chars) == block.text and not block.text.endswith((".", ";"))


def _shorten(line: str, max_chars: int) -> str:
    """Cut the middle of a long line: the start names the topic, the end introduces the list."""
    if len(line) <= max_chars:
        return line
    head = line[: max_chars * 2 // 3].rsplit(" ", 1)[0]
    tail = line[-max_chars // 3 :].split(" ", 1)[-1]
    return f"{head} … {tail}"
