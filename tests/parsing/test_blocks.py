from datetime import date

import pytest
from pydantic import ValidationError

from tax_rag.parsing.blocks import Amendment, Block, ChangeKind, Note


def amendment(law: str, law_date: date, kind: ChangeKind = ChangeKind.AMENDED) -> Amendment:
    return Amendment(kind=kind, law=law, law_date=law_date)


def law_block(**overrides) -> Block:
    fields = {
        "doc_id": "2755-17",
        "block_id": "n6951",
        "text": "1) перша група - фізичні особи - підприємці",
        "path": ("Розділ XIV", "Глава 1", "Ст. 291", "п. 291.4", "пп. 1"),
        "section": "XIV",
        "chapter": "1",
        "article": "291",
        "point": "291.4",
        "subpoints": ("1",),
        "anchor": "n6951",
        "revision_date": date(2026, 12, 13),
    }
    return Block(**fields | overrides)


def test_json_round_trip_keeps_everything():
    note = Note(
        text="{Підпункт 1 пункту 291.4 статті 291 із змінами}",
        amendments=(amendment("71-VIII", date(2014, 12, 28)),),
    )
    block = law_block(notes=(note,))
    assert Block.model_validate_json(block.model_dump_json()) == block


def test_pdf_block_needs_no_law_fields():
    block = Block(doc_id="rules.pdf", block_id="p3-1", text="Тривалість матчу", page=3)
    assert block.article is None
    assert block.last_amendment is None


def test_last_amendment_is_the_latest_across_notes():
    old = amendment("71-VIII", date(2014, 12, 28))
    new = amendment("1914-IX", date(2021, 11, 30), ChangeKind.REWORDED)
    middle = amendment("466-IX", date(2020, 1, 16))
    block = law_block(
        notes=(Note(text="{a}", amendments=(old, new)), Note(text="{b}", amendments=(middle,)))
    )
    assert block.last_amendment == new


def test_last_amendment_prefers_the_later_entry_on_equal_dates():
    day = date(2020, 1, 16)
    note = Note(text="{a}", amendments=(amendment("465-IX", day), amendment("466-IX", day)))
    assert law_block(notes=(note,)).last_amendment.law == "466-IX"


@pytest.mark.parametrize("bad", [{"text": ""}, {"page": 0}, {"artcle": "291"}])
def test_invalid_blocks_are_rejected(bad):
    with pytest.raises(ValidationError):
        law_block(**bad)
