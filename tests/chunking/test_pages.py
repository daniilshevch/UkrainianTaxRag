import pytest

from tax_rag.chunking.checks import ChunkingError, check_chunks
from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.pages import chunk_pages
from tax_rag.parsing.blocks import Block

TITLE = "ІНСТРУКЦІЯ РЕТАБОЛІЛ"


def chunk(*pages: list[str], max_chars: int = 2000) -> list[Chunk]:
    """Chunk a document and check that nothing is lost."""
    blocks = [
        Block(doc_id="d.pdf", block_id=f"p{page}-{n}", text=text, path=(TITLE,), page=page)
        for page, texts in enumerate(pages, start=1)
        for n, text in enumerate(texts, start=1)
    ]
    result = chunk_pages(blocks, ChunkingConfig(max_chars=max_chars, overlap_chars=20))
    check_chunks(blocks, result)
    assert all(c.char_len <= max_chars for c in result)
    return result


def test_page_that_fits_is_one_chunk():
    [result] = chunk(["Склад.", "Діюча речовина."])
    assert (result.text, result.context, result.page) == ("Склад.\nДіюча речовина.", TITLE, 1)


def test_pages_are_never_merged():
    assert [(c.text, c.page) for c in chunk(["Один."], ["Два."])] == [("Один.", 1), ("Два.", 2)]


def test_page_over_the_limit_is_divided_evenly():
    result = chunk(
        [f"Речення номер {n} про дозування препарату." for n in range(10, 32)], max_chars=800
    )
    sizes = [len(c.text) for c in result]
    assert len(sizes) == 2
    assert min(sizes) > 0.8 * max(sizes)


def test_phrase_before_a_list_goes_with_the_list():
    items = [f"- протипоказання номер {n};" for n in range(20)]
    first, *later = chunk(["Протипоказання:", *items[:12]], items[12:], max_chars=300)
    assert first.context == TITLE
    assert later
    assert all(c.context == f"{TITLE}\nПротипоказання:" for c in later)


@pytest.mark.parametrize("unfinished", ["Дозу треба", "Побічна дія"])
def test_unfinished_text_of_the_previous_page_is_in_the_context(unfinished):
    result = chunk(["Склад.", unfinished], ["Зменшувати поступово."])
    assert result[1].context == f"{TITLE}\n{unfinished}"
    assert (result[1].text, result[1].page) == ("Зменшувати поступово.", 2)


@pytest.mark.parametrize("last", ["Склад.", "•", "15"])
def test_other_text_of_the_previous_page_is_not_repeated(last):
    assert chunk([last], ["Дозування."])[1].context == TITLE


def test_long_paragraph_is_split_into_parts():
    paragraph = " ".join(f"Довге речення номер {n} про лікування." for n in range(30))
    result = chunk(["Коротко.", paragraph], max_chars=400)
    parts = [c for c in result if c.block_ids == ("p1-2",)]
    assert len(parts) > 2
    assert {c.page for c in parts} == {1}


def test_missing_paragraph_of_a_pdf_is_reported():
    block = Block(doc_id="d.pdf", block_id="p1-1", text="Склад.", page=1)
    with pytest.raises(ChunkingError, match="is in no chunk"):
        check_chunks([block], [])
