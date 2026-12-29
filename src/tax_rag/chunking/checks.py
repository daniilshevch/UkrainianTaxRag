"""Checks that chunks contain the whole law in force and nothing else."""

from collections import defaultdict
from collections.abc import Sequence

from tax_rag.chunking.chunks import Chunk
from tax_rag.parsing.blocks import Block


class ChunkingError(Exception):
    """The chunks do not match the blocks they were made from."""


def check_chunks(blocks: Sequence[Block], chunks: Sequence[Chunk]) -> None:
    """Raise if a chunk is not verbatim, or if a block in force is missing or incomplete.

    An introductory phrase may have no chunk of its own if it is in the context of others.
    """
    # Block ids are unique only inside a document.
    by_id = {(block.doc_id, block.block_id): block for block in blocks}
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ChunkingError("Chunk ids are not unique")

    parts: dict[tuple[str, str], list[str]] = defaultdict(list)
    for chunk in chunks:
        sources = [by_id[chunk.doc_id, block_id] for block_id in chunk.block_ids]
        if any(block.repealed for block in sources):
            raise ChunkingError(f"{chunk.chunk_id} contains a repealed block")
        if len(sources) == 1:
            parts[chunk.doc_id, sources[0].block_id].append(chunk.text)
        elif chunk.text != "\n".join(block.text for block in sources):
            raise ChunkingError(f"{chunk.chunk_id} differs from its blocks")
        else:
            for block in sources:
                parts[chunk.doc_id, block.block_id].append(block.text)

    contexts = "\n".join(chunk.context for chunk in chunks)
    for block in blocks:
        key = (block.doc_id, block.block_id)
        if key in parts:
            _check_parts(block, parts[key])
        elif has_content(block) and block.text not in contexts:
            raise ChunkingError(f"{block.block_id} ({' › '.join(block.path)}) is in no chunk")


def has_content(block: Block) -> bool:
    """Tell if the block must be searchable: not a heading, the preamble or repealed text."""
    if block.page is not None:  # A PDF: headings are not separated from the text
        return True
    in_article = block.article is not None and "\n" in block.text
    return not block.repealed and (block.point is not None or in_article)


def _check_parts(block: Block, parts: list[str]) -> None:
    """Parts may overlap, but only one separator may be left between them."""
    covered = search_from = 0
    for number, part in enumerate(parts):
        if part not in block.text:
            raise ChunkingError(f"A part of {block.block_id} is not verbatim: {part[:80]!r}")
        # A phrase may repeat inside a block, so take the last place that leaves no gap.
        latest = covered + 1 if number else 0
        start = block.text.rfind(part, search_from, latest + len(part))
        if start < 0 or block.text[covered:start].strip():
            raise ChunkingError(f"Text is missing between the parts of {block.block_id}")
        covered = max(covered, start + len(part))
        search_from = start + 1
    if covered < len(block.text):
        raise ChunkingError(f"The end of {block.block_id} is missing")
