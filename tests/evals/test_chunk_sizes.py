from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.chunk_sizes import chars_to_right, has_answer
from tax_rag.evals.unlp import UnlpQuestion
from tax_rag.retrieval.results import SearchResult


def result(rank: int, text: str, page: int, context: str = "") -> SearchResult:
    chunk = Chunk(
        chunk_id=str(rank),
        doc_id="x",
        block_ids=("b",),
        context=context,
        text=text,
        path=(),
        page=page,
    )
    return SearchResult(chunk=chunk, rank=rank, score=1)


QUESTION = UnlpQuestion(
    question_id="0",
    domain="d",
    text="Скільки?",
    options={"A": "15 Хвилин", "B": "2"},
    answer="A",
    doc_id="x",
    page=2,
    n_pages=9,
)


def test_all_text_up_to_the_right_chunk_counts():
    # 10 characters, then 4 of context, a line break and 5 of text
    results = [result(1, "а" * 10, 1), result(2, "б" * 5, 2, context="в" * 4), result(3, "г", 2)]
    assert chars_to_right(results, QUESTION.is_on_page) == 20


def test_nothing_right_is_never_within_a_budget():
    assert chars_to_right([result(1, "а", 1)], QUESTION.is_on_page) == float("inf")


def test_answer_must_be_in_the_text_of_the_right_page():
    assert has_answer(QUESTION, result(1, "Гра триває 15\nхвилин.", 2).chunk)
    assert not has_answer(QUESTION, result(1, "Гра триває довго.", 2).chunk)
    assert not has_answer(QUESTION, result(1, "Гра триває 15 хвилин.", 3).chunk)
    assert not has_answer(QUESTION, result(1, "Гра.", 2, context="15 хвилин").chunk)
