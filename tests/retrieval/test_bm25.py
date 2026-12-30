import math

import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.bm25 import BM25Retriever


def chunk(number: int, text: str, context: str = "") -> Chunk:
    return Chunk(
        chunk_id=f"doc#{number}",
        doc_id="doc",
        block_ids=(f"b{number}",),
        context=context,
        text=text,
        path=(),
    )


def ids(results) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_score_follows_the_formula():
    retriever = BM25Retriever([chunk(1, "ставка єдиного податку"), chunk(2, "інший текст")])
    [result] = retriever.search("ставка", k=5)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2.5))
    assert result.score == pytest.approx(expected, rel=1e-5)


def test_rare_word_is_worth_more_than_a_common_one():
    chunks = [chunk(1, "податок ставка"), chunk(2, "податок роялті"), chunk(3, "податок база")]
    results = BM25Retriever(chunks).search("податок роялті", k=3)
    assert ids(results)[0] == "doc#2"
    assert [r.rank for r in results] == [1, 2, 3]


def test_context_is_searched_too():
    chunks = [chunk(1, "текст", context="ПКУ › п. 291.4"), chunk(2, "текст", "ПКУ › п. 291.5")]
    assert ids(BM25Retriever(chunks).search("пункт 291.4", k=5)) == ["doc#1"]


def test_question_is_repaired_like_the_documents():
    chunks = [chunk(1, "лікування"), chunk(2, "дозування")]
    assert ids(BM25Retriever(chunks).search("лiкування", k=5)) == ["doc#1"]  # Latin "i"


def test_equal_scores_keep_the_document_order():
    chunks = [chunk(n, "однаковий текст") for n in range(20)]
    assert ids(BM25Retriever(chunks).search("текст", k=3)) == ["doc#0", "doc#1", "doc#2"]


@pytest.mark.parametrize("query", ["", "?", "невідоме"])
def test_no_known_words_gives_no_results(query):
    assert BM25Retriever([chunk(1, "текст")]).search(query, k=5) == []


def test_wrong_arguments_are_rejected():
    with pytest.raises(ValueError, match="at least one chunk"):
        BM25Retriever([])
    with pytest.raises(ValueError, match="positive"):
        BM25Retriever([chunk(1, "текст")]).search("текст", k=0)


def test_other_forms_of_a_word_are_found():
    chunks = [chunk(1, "сплата податку"), chunk(2, "тривалість гри")]
    assert ids(BM25Retriever(chunks).search("податки", k=5)) == ["doc#1"]
    assert BM25Retriever(chunks, words="forms").search("податки", k=5) == []
