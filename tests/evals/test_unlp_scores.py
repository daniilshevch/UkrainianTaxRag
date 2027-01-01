import json

import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.unlp import UnlpQuestion
from tax_rag.evals.unlp_scores import score_answer, summarize
from tax_rag.evals.unlp_tasks import choose_sample


def make_chunk(name, text, doc="x.pdf", page=1):
    return Chunk(
        chunk_id=name, doc_id=doc, block_ids=("b",), context="", text=text, path=(), page=page
    )


def make_question(number=0, domain="d", page=5):
    return UnlpQuestion(
        question_id=str(number),
        domain=domain,
        text="Яка ставка?",
        options={letter: letter for letter in "ABCDEF"},
        answer="B",
        doc_id="x.pdf",
        page=page,
        n_pages=20,
    )


SOURCES = [
    make_chunk("1", "Тривалість гри становить 10 хвилин", page=4),
    make_chunk("2", "Ставка роялті становить 5 відсотків", page=5),
    make_chunk("3", "Ставка роялті в іншому документі", doc="y.pdf", page=5),
]


def content(letter, *quotes):
    quotes = [{"source": source, "text": text} for source, text in quotes]
    return json.dumps({"quotes": quotes, "letter": letter})


def test_the_place_is_the_source_of_the_first_valid_quote():
    score = score_answer(
        make_question(),
        SOURCES,
        content("B", (1, "вигадана цитата моделі"), (2, "роялті становить 5")),
    )
    assert (score.answer, score.document, score.page) == (1, 1, 1)
    assert (score.quotes, score.valid_quotes) == (2, 1)
    assert score.total == 1


def test_the_best_chunk_is_used_without_a_valid_quote():
    score = score_answer(make_question(), SOURCES, content("B"))
    assert score.page == score.top_page == pytest.approx(0.95)  # One page of 20 away
    assert score.total == pytest.approx(0.9875)


def test_another_document_has_no_page_score():
    score = score_answer(make_question(), SOURCES, content("A", (3, "роялті в іншому документі")))
    assert (score.answer, score.document, score.page, score.total) == (0, 0, 0, 0)


def test_an_unreadable_answer_still_has_a_place():
    for broken in ("", '{"quotes": [', content("G")):
        score = score_answer(make_question(), SOURCES, broken)
        assert (score.answer, score.readable, score.document) == (0, False, 1)


def test_summary():
    scores = [
        score_answer(make_question(), SOURCES, content("B", (2, "Ставка роялті становить"))),
        score_answer(make_question(), SOURCES, content("A", (2, "такого тексту немає"))),
    ]
    metrics = summarize(scores)
    assert metrics["answer"] == metrics["valid quotes"] == 0.5
    assert metrics["metric"] == pytest.approx((1 + 0.4875) / 2)


def test_the_sample_is_fixed_and_keeps_the_domains():
    questions = [make_question(n, "a" if n < 60 else "b") for n in range(90)]
    sample = choose_sample(questions, 30)
    assert len(sample) == 30
    assert sum(q.domain == "a" for q in sample) == 20
    assert choose_sample(questions, 30) == sample
    assert set(q.question_id for q in choose_sample(questions, 12)) <= {
        q.question_id for q in sample
    }
    assert choose_sample(questions, 200) == questions
