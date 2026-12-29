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


def test_score_follows_the_formula():
    results = fuse([ranking("a b c"), ranking("c a")], k=3)
    assert names(results) == "a c b"
    assert [r.rank for r in results] == [1, 2, 3]
    assert [r.score for r in results] == pytest.approx([1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62])


def test_agreement_beats_one_first_place():
    first, second = ranking("a x1 x2 both"), ranking("b y1 y2 both")
    assert names(fuse([first, second], k=1)) == "both"
    # With a small constant the first places win.
    assert names(fuse([first, second], k=2, rrf_k=0)) == "a b"


def test_scores_of_the_searches_do_not_matter():
    lists = [ranking("a b", score=1000), ranking("b c", score=0.1)]
    same_lists = [ranking("a b", score=0.1), ranking("b c", score=1000)]
    assert fuse(lists, k=3) == fuse(same_lists, k=3)


def test_equal_scores_are_ordered_by_the_first_list():
    assert names(fuse([ranking("a b"), ranking("c d")], k=4)) == "a c b d"
    assert names(fuse([ranking("a b"), ranking("b a")], k=2)) == "a b"


def test_empty_list_does_not_change_the_order():
    assert names(fuse([[], ranking("a b c")], k=2)) == "a b"
    assert fuse([[], []], k=5) == []


def test_hybrid_gives_the_fusion_more_candidates_than_it_returns():
    first, second = FakeRetriever("a b both"), FakeRetriever("c d both")
    results = HybridRetriever([first, second], candidates=3).search("питання", k=1)
    assert names(results) == "both"
    assert first.asked == second.asked == [("питання", 3)]


def test_hybrid_never_asks_for_less_than_k():
    retriever = FakeRetriever("a b c d")
    assert len(HybridRetriever([retriever], candidates=2).search("питання", k=4)) == 4


def test_wrong_arguments_are_rejected():
    with pytest.raises(ValueError, match="k must be positive"):
        fuse([ranking("a")], k=0)
    with pytest.raises(ValueError, match="rrf_k"):
        fuse([ranking("a")], k=1, rrf_k=-1)
    with pytest.raises(ValueError, match="at least one"):
        HybridRetriever([])
    with pytest.raises(ValueError, match="candidates"):
        HybridRetriever([FakeRetriever("a")], candidates=0)
