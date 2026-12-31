import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.rerank import local
from tax_rag.rerank.base import RerankingRetriever, make_scorer, rerank
from tax_rag.retrieval.results import SearchResult


def results(names: str) -> list[SearchResult]:
    """Make search results from "a b c", the best first."""
    return [
        SearchResult(
            chunk=Chunk(
                chunk_id=name, doc_id="d", block_ids=("b",), context="Ст. 1", text=name, path=()
            ),
            rank=rank,
            score=1 / rank,
        )
        for rank, name in enumerate(names.split(), start=1)
    ]


def names(found: list[SearchResult]) -> str:
    return " ".join(r.chunk.chunk_id for r in found)


class FakeSearch:
    def __init__(self, found: str) -> None:
        self.found = results(found)
        self.asked: list[int] = []

    def search(self, query: str, k: int) -> list[SearchResult]:
        self.asked.append(k)
        return self.found[:k]


class FakeModel:
    def __init__(self, **scores: float) -> None:
        self.scores = scores
        self.read: list[tuple[str, list[str]]] = []

    def score(self, query, texts):
        self.read.append((query, list(texts)))
        return [self.scores[text.split("\n")[-1]] for text in texts]


def test_scores_of_the_model_decide_the_order():
    found = rerank("питання", results("a b c"), FakeModel(a=-2, b=0.5, c=7))
    assert names(found) == "c b a"
    assert [(r.rank, r.score) for r in found] == [(1, 7), (2, 0.5), (3, -2)]


def test_model_reads_the_question_and_the_text_with_context():
    model = FakeModel(a=1)
    rerank("питання", results("a"), model)
    assert model.read == [("питання", ["Ст. 1\na"])]


def test_equal_scores_keep_the_order_of_search():
    assert names(rerank("?", results("a b c"), FakeModel(a=1, b=2, c=1))) == "b a c"


def test_model_is_not_asked_about_nothing():
    model = FakeModel()
    assert rerank("?", [], model) == []
    assert model.read == []


@pytest.mark.parametrize("scores", [[1.0], [1.0, float("nan")]])
def test_broken_scores_are_an_error(scores):
    class Broken:
        def score(self, query, texts):
            return scores

    with pytest.raises(ValueError, match="The reranker gave"):
        rerank("?", results("a b"), Broken())


def test_chunk_from_a_low_place_can_become_the_first():
    search = FakeSearch("a b c d")
    retriever = RerankingRetriever(search, FakeModel(a=1, b=2, c=9, d=10), candidates=3)
    assert names(retriever.search("?", k=1)) == "c"  # "d" is not among the candidates
    assert search.asked == [3]


def test_there_are_never_fewer_candidates_than_k():
    search = FakeSearch("a b c")
    retriever = RerankingRetriever(search, FakeModel(a=1, b=2, c=3), candidates=1)
    assert names(retriever.search("?", k=3)) == "c b a"


def test_none_changes_nothing():
    search = FakeSearch("a b c")
    retriever = RerankingRetriever(search, make_scorer("none"))
    assert retriever.search("?", k=2) == search.found[:2]
    assert search.asked == [2]


def test_wrong_arguments_are_rejected():
    with pytest.raises(ValueError, match="candidates"):
        RerankingRetriever(FakeSearch("a"), None, candidates=0)
    with pytest.raises(ValueError, match="k must be positive"):
        RerankingRetriever(FakeSearch("a"), None).search("?", k=0)
    for name in ("other", "local:model", "local:@abc", "api:model@abc"):
        with pytest.raises(ValueError, match="Unknown reranker"):
            make_scorer(name)


def test_local_model_is_made_from_its_name_and_revision(monkeypatch):
    monkeypatch.setattr(local, "CrossEncoderScorer", lambda *args: args)
    assert make_scorer("local:org/model@abc") == ("org/model", "abc")
