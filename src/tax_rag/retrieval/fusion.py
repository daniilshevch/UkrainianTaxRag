"""Joins the results of several searches with weighted Reciprocal Rank Fusion (RRF).

    score(chunk) = sum over the lists of weight / (rrf_k + rank in this list)

Only ranks are used, because the scores of BM25 and the cosine similarity have different
scales. A list without the chunk adds nothing.
"""

import math
from collections.abc import Sequence

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import Retriever, SearchResult

# Chosen on the dev questions of UNLP, see decision 39. One setting for all questions.
RRF_K = 10
HYBRID_WEIGHTS = (0.6, 0.4)  # BM25, vector search
CANDIDATES = 50


def rrf_scores(
    rankings: Sequence[Sequence[str]], *, rrf_k: int, weights: Sequence[float]
) -> dict[str, float]:
    """Return the ids with their scores, the best first. Each ranking lists ids in order."""
    if rrf_k < 0:
        raise ValueError("rrf_k must not be negative")
    if len(weights) != len(rankings) or min(weights, default=0) < 0:
        raise ValueError("each list needs a weight that is not negative")
    parts: dict[str, list[float]] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, key in enumerate(ranking, start=1):
            parts.setdefault(key, []).append(weight / (rrf_k + rank))
    # fsum does not depend on the order of lists, so equal chunks get exactly equal scores.
    scores = {key: math.fsum(values) for key, values in parts.items()}
    # The sort is stable: equal scores keep the order of the first list, then the second.
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def fuse(
    rankings: Sequence[Sequence[SearchResult]],
    k: int,
    *,
    rrf_k: int = RRF_K,
    weights: Sequence[float] = HYBRID_WEIGHTS,
) -> list[SearchResult]:
    """Return the `k` best chunks of all lists. The defaults expect BM25 and vector results.

    A larger `rrf_k` makes the first places less special, so agreement between the lists
    matters more.
    """
    if k < 1:
        raise ValueError("k must be positive")
    chunks: dict[str, Chunk] = {r.chunk.chunk_id: r.chunk for ranking in rankings for r in ranking}
    ids = [[r.chunk.chunk_id for r in ranking] for ranking in rankings]
    best = list(rrf_scores(ids, rrf_k=rrf_k, weights=weights).items())[:k]
    return [
        SearchResult(chunk=chunks[key], rank=rank, score=score)
        for rank, (key, score) in enumerate(best, start=1)
    ]


class HybridRetriever:
    """Asks BM25 and vector search the same question and joins their answers."""

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        *,
        candidates: int = CANDIDATES,
        rrf_k: int = RRF_K,
        weights: Sequence[float] = HYBRID_WEIGHTS,
    ) -> None:
        """`candidates` is how many results each retriever gives to the fusion.

        It is larger than the final `k`: a chunk that both searches put in the 15th place
        may deserve the top 10, but the fusion must see it first.
        """
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self._retrievers = (bm25, dense)
        self._candidates = candidates
        self._settings = {"rrf_k": rrf_k, "weights": weights}

    def search(self, query: str, k: int) -> list[SearchResult]:
        depth = max(k, self._candidates)
        rankings = [retriever.search(query, depth) for retriever in self._retrievers]
        return fuse(rankings, k, **self._settings)
