"""A short text summary of chunks, to compare chunking settings."""

from collections import Counter
from collections.abc import Sequence

from tax_rag.chunking.checks import has_content
from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.parsing.blocks import Block
from tax_rag.parsing.report import percentile


def summarize(blocks: Sequence[Block], chunks: Sequence[Chunk], config: ChunkingConfig) -> str:
    lengths = sorted(chunk.char_len for chunk in chunks)
    texts = sorted(len(chunk.text) for chunk in chunks)
    contexts = sorted(len(chunk.context) for chunk in chunks)
    uses = Counter((chunk.doc_id, block_id) for chunk in chunks for block_id in chunk.block_ids)
    content = [block for block in blocks if has_content(block)]
    counts = [
        ("Blocks", len(blocks)),
        ("  in chunks", len(uses)),
        ("  only in the context", sum((b.doc_id, b.block_id) not in uses for b in content)),
        ("  repealed, left out", sum(b.repealed for b in blocks)),
        ("  headings, preamble", sum(not has_content(b) and not b.repealed for b in blocks)),
        ("Chunks", len(chunks)),
        ("  of several blocks", sum(len(chunk.block_ids) > 1 for chunk in chunks)),
        ("  parts of long blocks", sum(uses[c.doc_id, c.block_ids[0]] > 1 for c in chunks)),
        (f"  over {config.max_chars:,} characters", sum(n > config.max_chars for n in lengths)),
        ("  text under 200 characters", sum(n < 200 for n in texts)),
        ("Characters with context", sum(lengths)),
        ("  median per chunk", percentile(lengths, 50)),
        ("  90th percentile", percentile(lengths, 90)),
        ("  longest", lengths[-1]),
        ("Context, median", percentile(contexts, 50)),
        ("  90th percentile", percentile(contexts, 90)),
    ]
    return "\n".join(f"{name:<30}{value:>10,}" for name, value in counts)
