import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.metrics import difference_interval, first_right, mrr_at, recall_at
from tax_rag.retrieval.results import SearchResult


def results(*pages: int) -> list[SearchResult]:
    return [
        SearchResult(
            chunk=Chunk(
                chunk_id=str(n), doc_id="d", block_ids=("b",), context="", text="т", path=(), page=p
            ),
            rank=n,
            score=1,
        )
        for n, p in enumerate(pages, start=1)
    ]


def test_first_right_result_counts():
    assert first_right(results(5, 7, 7), lambda chunk: chunk.page == 7) == 2
    assert first_right(results(5, 6), lambda chunk: chunk.page == 7) is None
    assert first_right([], lambda chunk: True) is None


def test_recall_grows_with_k():
    places = [1, 4, None]
    assert recall_at(places, 1) == pytest.approx(1 / 3)
    assert recall_at(places, 3) == pytest.approx(1 / 3)
    assert recall_at(places, 4) == pytest.approx(2 / 3)


def test_mrr_is_the_average_of_reciprocal_places():
    assert mrr_at([1, 4, None], 10) == pytest.approx((1 + 0.25 + 0) / 3)
    assert mrr_at([1, 4, None], 3) == pytest.approx(1 / 3)


def test_no_questions_is_an_error():
    with pytest.raises(ValueError, match="no questions"):
        mrr_at([], 10)
    with pytest.raises(ValueError, match="no questions"):
        recall_at([], 5)


def test_interval_shows_if_a_change_may_be_an_accident():
    groups = [f"doc{n // 5}" for n in range(100)]
    assert difference_interval([0] * 100, [1] * 100, groups) == (1, 1)
    # Half of the documents became better, half became worse by the same amount.
    low, high = difference_interval([0, 1] * 50, [1, 0] * 50, [f"d{n % 20}" for n in range(100)])
    assert low < 0 < high


def test_one_document_is_weak_evidence():
    after = [1] * 10 + [0] * 90
    together = difference_interval([0] * 100, after, [f"doc{n // 10}" for n in range(100)])
    separate = difference_interval([0] * 100, after, [str(n) for n in range(100)])
    assert together[0] == 0 < separate[0]
