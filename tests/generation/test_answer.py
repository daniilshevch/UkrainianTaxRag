from tax_rag.chunking.chunks import Chunk
from tax_rag.generation.answer import REFUSAL, ModelAnswer, Quote, Refusal, check_answer
from tax_rag.generation.sentences import Support


def make_chunk(name, text, context=""):
    return Chunk(chunk_id=name, doc_id="d", block_ids=(name,), context=context, text=text, path=())


SOURCES = [
    make_chunk("a", "1) 3 відсотки доходу платника", context="293.3. Ставка встановлюється так:"),
    make_chunk("b", "Декларацію подають щокварталу, до 40 днів"),
]


def answer(text, *quotes, has_answer=True):
    quotes = [Quote(source=source, text=quote) for source, quote in quotes]
    return check_answer(ModelAnswer(quotes=quotes, has_answer=has_answer, answer=text), SOURCES)


def test_valid_quotes_become_citations():
    result = answer("Ставка 3% [1].", (1, "3 Відсотки  доходу платника"))
    assert result.text == "Ставка 3% [1]."
    assert [(c.source, c.chunk.chunk_id) for c in result.citations] == [(1, "a")]
    assert result.citations[0].quote == "3 відсотки доходу платника"  # As in the document
    assert (result.rejected, result.refusal) == ((), None)


def test_an_invented_quote_and_its_mark_are_removed():
    result = answer(
        "Ставка 3% [1]. Подають щомісяця [2].",
        (1, "3 відсотки доходу платника"),
        (2, "Декларацію подають щомісяця"),
    )
    assert result.text == "Ставка 3% [1]. Подають щомісяця."
    assert [c.source for c in result.citations] == [1]
    assert result.rejected == ("Декларацію подають щомісяця",)
    assert [s.support for s in result.sentences] == [Support.PROVEN, Support.FAILED]


def test_a_quote_must_be_in_the_named_source():
    for source in (0, 2, 3, -1):
        result = answer("Ставка 3%.", (source, "3 відсотки доходу платника"))
        assert result.refusal is Refusal.NO_VALID_QUOTE


def test_the_context_cannot_be_quoted():
    assert answer("Так [1].", (1, "Ставка встановлюється так")).refusal is Refusal.NO_VALID_QUOTE


def test_an_answer_without_quotes_becomes_a_refusal():
    result = answer("Ставка 3%.")
    assert (result.text, result.citations) == (REFUSAL, ())
    assert result.refusal is Refusal.NO_VALID_QUOTE


def test_the_model_may_refuse():
    for text, has_answer in (("", False), ("Не знаю", False), ("  ", True)):
        result = answer(text, (1, "3 відсотки доходу платника"), has_answer=has_answer)
        assert (result.text, result.citations) == (REFUSAL, ())
        assert result.refusal is Refusal.NO_ANSWER


def test_the_same_quote_is_shown_once():
    quote = (1, "3 відсотки доходу платника")
    assert len(answer("Ставка 3% [1].", quote, quote).citations) == 1


def test_sentences_without_a_proof_are_shown_with_a_warning():
    text = "Ставка 3% [1].\n- Подають щомісяця. [2]\n- Можна онлайн. Ставка 3% [1]."
    result = answer(text, (1, "3 відсотки доходу платника"))
    assert result.marked_text == (
        "Ставка 3% [1].\n- Подають щомісяця. (не підтверджено)\n"
        "- Можна онлайн. (не підтверджено) Ставка 3% [1]."
    )
    assert answer("Ставка 3%.").marked_text == REFUSAL
