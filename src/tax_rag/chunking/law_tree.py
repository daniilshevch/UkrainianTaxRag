"""Groups the blocks of a law into chunks along the tree of points.

A point that fits into the limit with everything inside it stays whole. Otherwise it is
divided between its subpoints, and small neighbours are packed together. Different points
are never merged, so a chunk always cites one point.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.parsing.blocks import Block

# The longest introductory line that is copied from a parent point into the context.
INTRO_CHARS = 300


@dataclass(slots=True, eq=False)
class _Node:
    block: Block
    children: list["_Node"] = field(default_factory=list)

    def blocks_in_force(self) -> list[Block]:
        own = [] if self.block.repealed else [self.block]
        return own + [block for child in self.children for block in child.blocks_in_force()]


def chunk_law(blocks: Iterable[Block], config: ChunkingConfig) -> list[Chunk]:
    """Return chunks in document order.

    Repealed blocks, the preamble and the signature are left out. Headings and
    introductory phrases become a part of the context. A single block longer than the
    limit is returned as it is.
    """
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
                chunks.append(_make_chunk([block], "", []))
    return chunks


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
    whole = _make_chunk(blocks, title, ancestors)
    if whole.char_len <= config.max_chars or not node.children:
        yield whole
        return

    # The text of the point itself goes first and is packed with its first subpoints.
    # Later chunks do not contain it, so they repeat its introductory line in the context.
    inside = [*ancestors, node.block]
    current = None if node.block.repealed else _make_chunk([node.block], title, ancestors)
    packed = [] if node.block.repealed else [node.block]
    context_blocks = ancestors
    for child in node.children:
        added = child.blocks_in_force()
        if not added:
            continue
        if current:
            extended = _make_chunk(packed + added, title, context_blocks)
            if extended.char_len <= config.max_chars:
                current, packed = extended, packed + added
                continue
            if packed != [node.block] or not _is_only_intro(node.block):
                yield current
        current, packed, context_blocks = _make_chunk(added, title, inside), added, inside
        if current.char_len > config.max_chars:
            yield from _split(child, title, inside, config)
            current, packed = None, []
    if current:
        yield current


def _make_chunk(blocks: list[Block], title: str, ancestors: list[Block]) -> Chunk:
    chunk = Chunk.from_blocks(blocks, context="")
    lines = [" › ".join(chunk.path), title, *(_intro(block) for block in ancestors)]
    return chunk.model_copy(update={"context": "\n".join(line for line in lines if line)})


def _nearest_title(path: tuple[str, ...], titles: dict[tuple[str, ...], str]) -> str:
    """Return the title of the article, or of the subsection where there are no articles."""
    for depth in range(len(path) - 1, 0, -1):
        if path[:depth] in titles:
            return titles[path[:depth]]
    return ""


def _intro(block: Block) -> str:
    """Return what a subpoint needs from its parent: the topic and the phrase before the list."""
    first, *rest = block.text.split("\n")
    lines = [_shorten(first)]
    if rest and rest[-1].endswith(":"):
        lines.append(_shorten(rest[-1]))
    return "\n".join(lines)


def _is_only_intro(block: Block) -> bool:
    """Tell if the block is a phrase or title that every subpoint repeats in its context.

    Alone it looks like a good match for a question but holds no answer:
    "291.5. Не можуть бути платниками єдиного податку першої - третьої груп:".
    """
    return _intro(block) == block.text and not block.text.endswith((".", ";"))


def _shorten(line: str) -> str:
    """Cut the middle of a long line: the start names the topic, the end introduces the list."""
    if len(line) <= INTRO_CHARS:
        return line
    head = line[: INTRO_CHARS * 2 // 3].rsplit(" ", 1)[0]
    tail = line[-INTRO_CHARS // 3 :].split(" ", 1)[-1]
    return f"{head} … {tail}"
