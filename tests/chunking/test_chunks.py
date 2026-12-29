from datetime import date

import pytest
from pydantic import ValidationError

from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.parsing.blocks import Amendment, Block, ChangeKind, Note


def item(number: str, *laws: tuple[str, date], **overrides) -> Block:
    amendments = tuple(
        Amendment(kind=ChangeKind.AMENDED, law=law, law_date=day) for law, day in laws
    )
    fields = {
        "doc_id": "2755-17",
        "block_id": f"n{number}",
        "anchor": f"n{number}",
        "text": f"{number}) текст",
        "path": ("ПКУ", "Розділ XIV", "Ст. 291", "п. 291.4", f"пп. {number}"),
        "section": "XIV",
        "article": "291",
        "point": "291.4",
        "subpoints": (number,),
        "revision_date": date(2026, 12, 13),
        "notes": (Note(text="{...}", amendments=amendments),) if laws else (),
    }
    return Block(**fields | overrides)


def test_one_block_keeps_its_full_position():
    chunk = Chunk.from_blocks([item("2")], context="Ст. 291. Загальні положення")
    assert chunk.path[-2:] == ("п. 291.4", "пп. 2")
    assert (chunk.section, chunk.article, chunk.point) == ("XIV", "291", "291.4")
    assert chunk.subpoints == ("2",)
    assert chunk.anchor == "n2"
    assert chunk.chunk_id == "2755-17@2026-12-13#n2.0"


def test_merged_blocks_keep_only_the_shared_position():
    chunk = Chunk.from_blocks([item("1"), item("2")], context="")
    assert chunk.path == ("ПКУ", "Розділ XIV", "Ст. 291", "п. 291.4")
    assert chunk.point == "291.4"
    assert chunk.subpoints == ()
    assert chunk.block_ids == ("n1", "n2")
    assert chunk.text == "1) текст\n2) текст"


def test_quoted_text_does_not_contain_the_context():
    chunk = Chunk.from_blocks([item("2")], context="ПКУ › Ст. 291")
    assert chunk.text == "2) текст"
    assert chunk.search_text == "ПКУ › Ст. 291\n2) текст"
    assert chunk.char_len == len(chunk.search_text)


def test_last_amendment_is_the_latest_of_all_blocks():
    blocks = [
        item("1", ("1914-IX", date(2021, 11, 30))),
        item("2", ("71-VIII", date(2014, 12, 28))),
        item("3"),
    ]
    chunk = Chunk.from_blocks(blocks, context="")
    assert (chunk.last_amended_by, chunk.last_amended_date) == ("1914-IX", date(2021, 11, 30))


def test_parts_of_a_long_block_have_different_ids():
    parts = [
        Chunk.from_blocks([item("2")], context="", text=text, part=number)
        for number, text in enumerate(["2) перша", "друга"])
    ]
    assert [p.chunk_id[-4:] for p in parts] == ["n2.0", "n2.1"]
    assert [p.text for p in parts] == ["2) перша", "друга"]


def test_pdf_chunk_without_law_fields():
    block = Block(doc_id="rules.pdf", block_id="p3-1", text="Тривалість матчу", page=3)
    chunk = Chunk.from_blocks([block], context="")
    assert (chunk.page, chunk.article, chunk.path) == (3, None, ())
    assert chunk.search_text == "Тривалість матчу"
    assert Chunk.model_validate_json(chunk.model_dump_json()) == chunk


def test_config_name_and_limits():
    assert ChunkingConfig().name == "tree-2000-200"
    with pytest.raises(ValidationError, match="overlap_chars"):
        ChunkingConfig(max_chars=200, overlap_chars=200)
