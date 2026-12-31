"""The last step of search: a slow and exact model orders a few chunks from a fast search.

    question -> search -> candidates -> reranker -> the k best

A reranker cannot find a chunk that is not among the candidates.
"""

import math
from collections.abc import Sequence
from typing import Protocol

from tax_rag.retrieval.results import Retriever, SearchResult

RERANK_CANDIDATES = 20  # More are slower and could help only a few questions (decision 46)


class PairScorer(Protocol):
    """A model that reads a question and a text together.

    It only gives scores. The order is made here, so a local model, an API and saved scores
    are used in the same way.
    """

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        """Return one number per text, in the same order. A larger number is better."""
        ...


def rerank(query: str, results: Sequence[SearchResult], scorer: PairScorer) -> list[SearchResult]:
    """Order the results by the scores of the model, with new ranks.

    The model reads the text with its context, because a point often makes sense only
    together with the name of its article or document. Equal scores keep the order of search.
    """
    if not results:
        return []
    scores = [float(s) for s in scorer.score(query, [r.chunk.search_text for r in results])]
    if len(scores) != len(results):
        raise ValueError(f"The reranker gave {len(scores)} scores for {len(results)} texts")
    if not all(map(math.isfinite, scores)):
        raise ValueError("The reranker gave a score that is not a finite number")
    pairs = sorted(zip(scores, results, strict=True), key=lambda pair: pair[0], reverse=True)
    return [
        SearchResult(chunk=result.chunk, rank=rank, score=score)
        for rank, (score, result) in enumerate(pairs, start=1)
    ]


class RerankingRetriever:
    """A search followed by a reranker. It is a `Retriever` too, so it fits everywhere."""

    def __init__(
        self,
        retriever: Retriever,
        scorer: PairScorer | None,
        *,
        candidates: int = RERANK_CANDIDATES,
    ) -> None:
        """Without a `scorer` the results of the search are returned unchanged."""
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self._retriever = retriever
        self._scorer = scorer
        self._candidates = candidates

    def search(self, query: str, k: int) -> list[SearchResult]:
        """Return the `k` best. The model reads all candidates, even if `k` is small."""
        if k < 1:
            raise ValueError("k must be positive")
        if self._scorer is None:
            return self._retriever.search(query, k)
        found = self._retriever.search(query, max(k, self._candidates))
        return rerank(query, found, self._scorer)[:k]


def make_scorer(name: str) -> PairScorer | None:
    """Make the model named in RAG_RERANKER: "none" or "local:<model>@<revision>".

    The revision is required, because the files behind a model name can change.
    """
    if name == "none":
        return None
    kind, _, rest = name.partition(":")
    model, _, revision = rest.partition("@")
    if kind != "local" or not model or not revision:
        raise ValueError(f"Unknown reranker {name!r}: use 'none' or 'local:<model>@<revision>'")
    from tax_rag.rerank.local import CrossEncoderScorer

    return CrossEncoderScorer(model, revision)
