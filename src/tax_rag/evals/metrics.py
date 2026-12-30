"""Search metrics. All of them need only the place of the first right result.

Recall@k = share of questions with a right result among the first k
MRR      = average of 1 / place, or 0 for a question without a right result
"""

from collections.abc import Callable, Sequence

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import SearchResult


def first_right(results: Sequence[SearchResult], is_right: Callable[[Chunk], bool]) -> int | None:
    """Return the place of the first right result, counted from 1, or None."""
    return next((r.rank for r in results if is_right(r.chunk)), None)


def recall_at(places: Sequence[int | None], k: int) -> float:
    _check(places)
    return sum(place is not None and place <= k for place in places) / len(places)


def mrr(places: Sequence[int | None]) -> float:
    """The depth of the search matters: a right result below it counts as not found."""
    _check(places)
    return sum(1 / place for place in places if place is not None) / len(places)


def _check(places: Sequence[int | None]) -> None:
    if not places:
        raise ValueError("no questions to measure")
