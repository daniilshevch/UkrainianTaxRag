import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.metrics import first_right, mrr, recall_at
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
    assert mrr([1, 4, None]) == pytest.approx((1 + 0.25 + 0) / 3)


def test_no_questions_is_an_error():
    with pytest.raises(ValueError, match="no questions"):
        mrr([])
    with pytest.raises(ValueError, match="no questions"):
        recall_at([], 5)
