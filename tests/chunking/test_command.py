import pytest

from tax_rag.chunking.__main__ import main
from tax_rag.chunking.checks import ChunkingError, check_chunks
from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.law_tree import chunk_law
from tax_rag.parsing.blocks import Block, read_records, write_blocks
from tax_rag.parsing.notes import separate_notes
from tax_rag.parsing.rada_html import Paragraph
from tax_rag.parsing.structure import build_blocks

TEXTS = (
    "Стаття 291. Загальні положення",
    "291.4. Групи платників:",
    "1) перша група. " + " ".join(f"Довге речення {n} про умови." for n in range(30)),
    "2) друга група;",
    "291.5. Виключено.",
)


@pytest.fixture
def blocks() -> list[Block]:
    paragraphs = separate_notes(Paragraph(text.strip(), f"n{i}") for i, text in enumerate(TEXTS))
    return build_blocks(paragraphs, doc_id="2755-17", title="ПКУ")


@pytest.fixture
def chunks(blocks) -> list[Chunk]:
    return chunk_law(blocks, ChunkingConfig(max_chars=400, overlap_chars=60))


def test_command_saves_chunks_and_prints_a_report(blocks, tmp_path, capsys):
    source = tmp_path / "law.jsonl"
    write_blocks(blocks, source)
    main(
        [str(source), "--max-chars", "400", "--overlap-chars", "60", "--output-dir", str(tmp_path)]
    )
    saved = read_records(Chunk, tmp_path / "law_tree-400-60.jsonl")
    assert saved == chunk_law(blocks, ChunkingConfig(max_chars=400, overlap_chars=60))
    assert "Every block in force is covered" in capsys.readouterr().out


def test_correct_chunks_pass_the_check(blocks, chunks):
    assert len(chunks) > 2
    check_chunks(blocks, chunks)


def test_repeated_sentences_pass_the_check():
    block = Block(doc_id="d", block_id="n1", text=" ".join(["Те саме речення."] * 40), point="1")
    config = ChunkingConfig(max_chars=200, overlap_chars=40)
    check_chunks([block], chunk_law([block], config))


def test_missing_block_is_reported(blocks, chunks):
    with pytest.raises(ChunkingError, match="n3 .* is in no chunk"):
        check_chunks(blocks, [c for c in chunks if "n3" not in c.block_ids])


@pytest.mark.parametrize(("position", "message"), [(1, "between the parts"), (-1, "The end")])
def test_missing_part_is_reported(blocks, chunks, position, message):
    parts = [c for c in chunks if c.block_ids == ("n2",)]
    assert len(parts) > 2
    removed = parts[position]
    with pytest.raises(ChunkingError, match=message):
        check_chunks(blocks, [c for c in chunks if c is not removed])


def test_changed_text_is_reported(blocks, chunks):
    changed = [c.model_copy(update={"text": c.text.replace("Довге", "Коротке")}) for c in chunks]
    with pytest.raises(ChunkingError, match="not verbatim"):
        check_chunks(blocks, changed)


def test_repealed_block_is_reported(blocks, chunks):
    repealed = next(b for b in blocks if b.repealed)
    with pytest.raises(ChunkingError, match="repealed"):
        check_chunks(blocks, [*chunks, Chunk.from_blocks([repealed], context="")])
