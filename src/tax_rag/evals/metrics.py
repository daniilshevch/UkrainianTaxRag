"""Search metrics. All of them need only the place of the first right result.

Recall@k = share of questions with a right result among the first k
MRR@k    = average of 1 / place, or 0 for a question without a right result in the first k
"""

from collections.abc import Callable, Sequence

import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import SearchResult


def first_right(results: Sequence[SearchResult], is_right: Callable[[Chunk], bool]) -> int | None:
    """Return the place of the first right result, counted from 1, or None."""
    return next((r.rank for r in results if is_right(r.chunk)), None)


def recall_at(places: Sequence[int | None], k: int) -> float:
    _check(places)
    return sum(place is not None and place <= k for place in places) / len(places)


def mrr_at(places: Sequence[int | None], k: int) -> float:
    _check(places)
    return sum(1 / place for place in places if place is not None and place <= k) / len(places)


def difference_interval(
    before: Sequence[float], after: Sequence[float], groups: Sequence[str]
) -> tuple[float, float]:
    """Return the 95% interval of the average change, by a paired bootstrap.

    Both lists have a value for each question, for example 1 if it was answered. The
    documents (`groups`) are drawn again with repetition 10,000 times, because questions
    about one document are alike and are not independent evidence. If the interval
    contains 0, the change may be an accident.
    """
    if not len(before) == len(after) == len(groups) or not groups:
        raise ValueError("each question needs a value before, a value after and a group")
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    change = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    sums, sizes = np.bincount(index, weights=change), np.bincount(index)
    drawn = np.random.default_rng(0).integers(len(sizes), size=(10_000, len(sizes)))
    averages = sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    low, high = np.percentile(averages, [2.5, 97.5])
    return float(low), float(high)


def _check(places: Sequence[int | None]) -> None:
    if not places:
        raise ValueError("no questions to measure")
