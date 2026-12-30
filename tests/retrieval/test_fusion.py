import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.fusion import HybridRetriever, fuse
from tax_rag.retrieval.results import SearchResult


def ranking(names: str, score: float = 1.0) -> list[SearchResult]:
    """Make a list of results from "a b c", the best first."""
    return [
        SearchResult(
            chunk=Chunk(
                chunk_id=name, doc_id="doc", block_ids=("b",), context="", text="т", path=()
            ),
            rank=rank,
            score=score,
        )
        for rank, name in enumerate(names.split(), start=1)
    ]


def names(results: list[SearchResult]) -> str:
    return " ".join(r.chunk.chunk_id for r in results)


class FakeRetriever:
    def __init__(self, found: str) -> None:
        self.found = ranking(found)
        self.asked: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[SearchResult]:
        self.asked.append((query, k))
        return self.found[:k]


EQUAL = {"rrf_k": 60, "weights": (1, 1)}


def test_score_follows_the_formula():
    results = fuse([ranking("a b c"), ranking("c a")], k=3, **EQUAL)
    assert names(results) == "a c b"
    assert [r.rank for r in results] == [1, 2, 3]
    assert [r.score for r in results] == pytest.approx([1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62])


def test_weight_multiplies_the_part_of_its_list():
    results = fuse([ranking("a b"), ranking("b")], k=2, rrf_k=10, weights=(0.6, 0.4))
    assert names(results) == "b a"
    assert [r.score for r in results] == pytest.approx([0.6 / 12 + 0.4 / 11, 0.6 / 11])


def test_weight_decides_between_two_first_places():
    lists = [ranking("a"), ranking("b")]
    assert names(fuse(lists, k=2, rrf_k=10, weights=(0.6, 0.4))) == "a b"
    assert names(fuse(lists, k=2, rrf_k=10, weights=(0.4, 0.6))) == "b a"


def test_agreement_beats_one_first_place():
    first, second = ranking("a x1 x2 both"), ranking("b y1 y2 both")
    assert names(fuse([first, second], k=1, **EQUAL)) == "both"
    # With a small constant the first places win.
    assert names(fuse([first, second], k=2, rrf_k=0, weights=(1, 1))) == "a b"


def test_scores_of_the_searches_do_not_matter():
    lists = [ranking("a b", score=1000), ranking("b c", score=0.1)]
    same_lists = [ranking("a b", score=0.1), ranking("b c", score=1000)]
    assert fuse(lists, k=3) == fuse(same_lists, k=3)


def test_equal_scores_are_ordered_by_the_first_list():
    assert names(fuse([ranking("a b"), ranking("c d")], k=4, **EQUAL)) == "a c b d"
    assert names(fuse([ranking("a b"), ranking("b a")], k=2, **EQUAL)) == "a b"


def test_empty_list_does_not_change_the_order():
    assert names(fuse([[], ranking("a b c")], k=2)) == "a b"
    assert fuse([[], []], k=5) == []


def test_hybrid_gives_the_fusion_more_candidates_than_it_returns():
    first, second = FakeRetriever("a b both"), FakeRetriever("c d both")
    hybrid = HybridRetriever(first, second, candidates=3, **EQUAL)
    assert names(hybrid.search("питання", k=1)) == "both"
    assert first.asked == second.asked == [("питання", 3)]


def test_hybrid_never_asks_for_less_than_k():
    hybrid = HybridRetriever(FakeRetriever("a b c d"), FakeRetriever(""), candidates=2)
    assert len(hybrid.search("питання", k=4)) == 4


def test_wrong_arguments_are_rejected():
    lists = [ranking("a"), ranking("b")]
    with pytest.raises(ValueError, match="k must be positive"):
        fuse(lists, k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        fuse(lists, k=1, rrf_k=-1)
    for weights in [(1,), (1, -1)]:
        with pytest.raises(ValueError, match="weight"):
            fuse(lists, k=1, weights=weights)
    with pytest.raises(ValueError, match="candidates"):
        HybridRetriever(FakeRetriever("a"), FakeRetriever("b"), candidates=0)
