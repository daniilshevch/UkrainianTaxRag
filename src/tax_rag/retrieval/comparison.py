"""Shows one question through all searches: which of them found each chunk, and where."""

from collections.abc import Sequence
from typing import NamedTuple

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.fusion import fuse
from tax_rag.retrieval.results import SearchResult


class Row(NamedTuple):
    """The places of one chunk. None means that the search did not give this chunk."""

    chunk: Chunk
    hybrid: int
    bm25: int | None
    dense: int | None


def compare(bm25: Sequence[SearchResult], dense: Sequence[SearchResult], k: int) -> list[Row]:
    """Return the chunks that are in the top `k` of at least one search, by hybrid place."""
    bm25_ranks = {r.chunk.chunk_id: r.rank for r in bm25}
    dense_ranks = {r.chunk.chunk_id: r.rank for r in dense}
    rows = [
        Row(r.chunk, r.rank, bm25_ranks.get(r.chunk.chunk_id), dense_ranks.get(r.chunk.chunk_id))
        for r in fuse([bm25, dense], k=max(1, len(bm25) + len(dense)))
    ]
    return [row for row in rows if any(place and place <= k for place in row[1:])]


def format_rows(rows: Sequence[Row], k: int, width: int = 100) -> str:
    """Make a table. A line separates the hybrid top `k` from the chunks that it lost."""
    lines = ["hybrid  BM25  vector"]
    for row in rows:
        if row.hybrid > k and "-" * width not in lines:
            lines.append("-" * width)
        places = [str(place or "-") for place in (row.hybrid, row.bm25, row.dense)]
        chunk = row.chunk
        where = " › ".join(chunk.path) or chunk.doc_id
        if chunk.page is not None:
            where += f", p. {chunk.page}"
        text = " ".join(chunk.text.split())
        if len(text) > width - 22:
            text = text[: width - 25] + "..."
        lines.append(f"{places[0]:>6}  {places[1]:>4}  {places[2]:>6}  {where}")
        lines.append(f"{'':22}{text}")
    return "\n".join(lines)
