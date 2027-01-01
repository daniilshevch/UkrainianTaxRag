from datetime import date

from tax_rag.chunking.chunks import Chunk
from tax_rag.generation.prompt import INSTRUCTIONS, build_prompt, within_budget


def make_chunk(text, context="", revision=None):
    return Chunk(
        chunk_id=text,
        doc_id="d",
        block_ids=("b",),
        context=context,
        text=text,
        path=(),
        revision_date=revision,
    )


def test_sources_are_numbered_and_the_question_is_last():
    law = make_chunk("291.4. Групи платників", "ПКУ › Ст. 291 › п. 291.4", date(2027, 1, 1))
    messages = build_prompt(" Які є групи? ", [law, make_chunk("Інший текст")])
    assert messages == [
        ("system", INSTRUCTIONS),
        (
            "human",
            "Джерело [1] (редакція від 01.01.2027)\n"
            "Розташування: ПКУ › Ст. 291 › п. 291.4\n"
            "Текст:\n291.4. Групи платників\n\n"
            "Джерело [2]\nТекст:\nІнший текст\n\n"
            "Питання: Які є групи?",
        ),
    ]


def test_chunks_are_taken_in_order_while_they_fit():
    chunks = [make_chunk("a" * 40), make_chunk("b" * 50), make_chunk("c" * 20), make_chunk("d")]
    assert within_budget(chunks, 100) == chunks[:2]  # "d" would fit, but "c" is better than it
    assert within_budget(chunks, 110) == chunks[:3]
    assert within_budget(chunks, 10) == chunks[:1]  # Something must be read
    assert within_budget([], 10) == []
