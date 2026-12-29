"""Joins the results of several searches with Reciprocal Rank Fusion (RRF).

    score(chunk) = sum over the lists of 1 / (rrf_k + rank in this list)

Only ranks are used, because the scores of BM25 and the cosine similarity have different
scales. A list without the chunk adds nothing.
"""

import math
from collections.abc import Sequence

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import Retriever, SearchResult


def fuse(
    rankings: Sequence[Sequence[SearchResult]], k: int, *, rrf_k: int = 60
) -> list[SearchResult]:
    """Return the `k` best chunks of all lists.

    A larger `rrf_k` makes the first places less special, so agreement between the lists
    matters more. Equal scores are ordered by the first list, then by the second.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if rrf_k < 0:
        raise ValueError("rrf_k must not be negative")
    chunks: dict[str, Chunk] = {}
    parts: dict[str, list[float]] = {}
    for ranking in rankings:
        for result in ranking:
            key = result.chunk.chunk_id
            chunks.setdefault(key, result.chunk)
            parts.setdefault(key, []).append(1 / (rrf_k + result.rank))
    # fsum does not depend on the order of lists, so equal chunks get exactly equal scores.
    scores = {key: math.fsum(values) for key, values in parts.items()}
    best = sorted(scores, key=scores.__getitem__, reverse=True)[:k]  # Stable for equal scores
    return [
        SearchResult(chunk=chunks[key], rank=rank, score=scores[key])
        for rank, key in enumerate(best, start=1)
    ]


class HybridRetriever:
    """Asks every retriever the same question and joins their answers."""

    def __init__(
        self, retrievers: Sequence[Retriever], *, candidates: int = 50, rrf_k: int = 60
    ) -> None:
        """`candidates` is how many results each retriever gives to the fusion.

        It is larger than the final `k`: a chunk that both searches put in the 15th place
        may deserve the top 10, but the fusion must see it first.
        """
        if not retrievers:
            raise ValueError("a hybrid search needs at least one retriever")
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self._retrievers = list(retrievers)
        self._candidates = candidates
        self._rrf_k = rrf_k

    def search(self, query: str, k: int) -> list[SearchResult]:
        depth = max(k, self._candidates)
        rankings = [retriever.search(query, depth) for retriever in self._retrievers]
        return fuse(rankings, k, rrf_k=self._rrf_k)
