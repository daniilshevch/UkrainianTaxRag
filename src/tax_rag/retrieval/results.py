"""What all search methods have in common."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from pydantic import Field

from tax_rag.chunking.chunks import Chunk
from tax_rag.parsing.blocks import Record


class SearchResult(Record):
    chunk: Chunk
    rank: int = Field(ge=1)
    score: float  # Comparable only within one search method


class Retriever(Protocol):
    """Fusion, evaluation and the API depend on this, not on a concrete method."""

    def search(self, query: str, k: int) -> list[SearchResult]:
        """Return at most `k` results, the best first."""
        ...


def make_results(
    chunks: Sequence[Chunk], scores: np.ndarray, order: np.ndarray
) -> list[SearchResult]:
    """`order` has the positions of the found chunks, the best first."""
    return [
        SearchResult(chunk=chunks[i], rank=rank, score=float(scores[i]))
        for rank, i in enumerate(order, start=1)
    ]
