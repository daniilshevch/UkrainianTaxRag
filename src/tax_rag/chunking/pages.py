"""Groups the paragraphs of a PDF into chunks. A chunk never goes beyond its page."""

from collections.abc import Sequence
from itertools import groupby
from math import ceil

from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.context import open_list, shorten
from tax_rag.chunking.long_blocks import split_long
from tax_rag.parsing.blocks import Block


def chunk_pages(blocks: Sequence[Block], config: ChunkingConfig) -> list[Chunk]:
    """Return chunks in document order. Documents are never merged."""
    documents = groupby(blocks, key=lambda block: block.doc_id)
    return [chunk for _, group in documents for chunk in _chunk_document(list(group), config)]


def _chunk_document(blocks: Sequence[Block], config: ChunkingConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    texts = [block.text for block in blocks]
    start = 0
    for _, page in groupby(blocks, key=lambda block: block.page):
        end = start + len(list(page))
        while start < end:
            context = _context(blocks, texts, start, config)
            size = _count_blocks(texts[start:end], config.max_chars - len(context) - 1)
            chunk = Chunk.from_blocks(blocks[start : start + size], context=context)
            chunks.extend(split_long(chunk, blocks[start], config) if size == 1 else [chunk])
            start += size
    return chunks


def _count_blocks(texts: Sequence[str], room: int) -> int:
    """Return how many blocks to take from the rest of the page.

    The rest is divided evenly: otherwise a page a little over the limit would give one
    full chunk and one tiny chunk.
    """
    rest = sum(len(text) + 1 for text in texts)
    target = rest / max(ceil(rest / max(room, 1)), 1)
    size = 0
    for count, text in enumerate(texts):
        if count and (size >= target or size + len(text) > room):
            return count
        size += len(text) + 1
    return len(texts)


def _context(
    blocks: Sequence[Block], texts: Sequence[str], start: int, config: ChunkingConfig
) -> str:
    """Return the title of the document and what the chunk needs from the text before it."""
    lines = [" › ".join(blocks[start].path)]
    phrase = open_list(texts[:start])
    if phrase is not None:
        lines.append(texts[phrase])
    # A sentence or a heading may be cut off by the end of the previous page. The page
    # number stays exact, because this text is only in the context.
    is_new_page = start > 0 and blocks[start].page != blocks[start - 1].page
    if is_new_page and _is_unfinished(texts[start - 1]):
        lines.append(texts[start - 1])
    return "\n".join(shorten(line, config.intro_chars) for line in lines if line)


def _is_unfinished(text: str) -> bool:
    """Tell if a sentence or a heading goes on; a lone number or bullet says nothing."""
    has_words = any(char.isalpha() for char in text)
    return has_words and not text.endswith((".", ";", ":", "!", "?"))
