from tax_rag.chunking.chunks import Chunk, ChunkingConfig
from tax_rag.chunking.law_tree import INTRO_CHARS, chunk_law
from tax_rag.parsing.notes import separate_notes
from tax_rag.parsing.rada_html import Paragraph
from tax_rag.parsing.structure import build_blocks


def chunk(*texts: str, max_chars: int) -> list[Chunk]:
    paragraphs = separate_notes(Paragraph(text, f"n{i}") for i, text in enumerate(texts))
    blocks = build_blocks(paragraphs, doc_id="2755-17", title="ПКУ")
    return chunk_law(blocks, ChunkingConfig(max_chars=max_chars, overlap_chars=0))


HEADINGS = ("РОЗДІЛ XIV. РЕЖИМИ", "Стаття 291. Загальні положення")
LIST = ("291.4. Платники поділяються на групи:", "1) перша;", "2) друга;", "3) третя.")


def texts(chunks: list[Chunk]) -> list[str]:
    return [c.text for c in chunks]


def test_point_that_fits_stays_whole():
    [result] = chunk(*HEADINGS, *LIST, max_chars=1000)
    assert result.text == "\n".join(LIST)
    assert result.context == "ПКУ › Розділ XIV › Ст. 291 › п. 291.4\nСтаття 291. Загальні положення"
    assert result.point == "291.4"


def test_small_points_are_not_merged_with_each_other():
    result = chunk(*HEADINGS, "291.1. Перший.", "291.2. Другий.", max_chars=1000)
    assert [c.point for c in result] == ["291.1", "291.2"]


def test_divided_point_repeats_its_introduction():
    items = [f"{n}) {'слово ' * 20}кінець;" for n in range(1, 5)]
    result = chunk(*HEADINGS, LIST[0], *items, max_chars=400)
    assert len(result) > 1
    assert result[0].text.startswith(LIST[0])
    for later in result[1:]:
        assert later.context.endswith("\n" + LIST[0])
        assert LIST[0] not in later.text
    assert "\n".join(texts(result)) == "\n".join([LIST[0], *items])
    assert all(c.char_len <= 400 for c in result)


def test_small_neighbours_are_packed_together():
    items = [f"{n}) {'слово ' * 10}кінець;" for n in range(1, 9)]
    result = chunk(*HEADINGS, LIST[0], *items, max_chars=400)
    assert max(len(c.block_ids) for c in result) >= 2
    # Two neighbouring chunks would not fit into one.
    for left, right in zip(result[1:], result[2:], strict=False):
        assert left.char_len + len(right.text) > 400


def test_nested_items_get_all_introductions():
    letters = [f"{letter}) {'слово ' * 30}" for letter in "абв"]
    result = chunk(
        "Підрозділ 10. Інші положення",
        "16-1. Встановлюється військовий збір.",
        "1.3. Ставка збору становить:",
        "1) для платників:",
        *letters,
        max_chars=420,
    )
    last = result[-1]
    assert last.subpoints == ("1.3", "1", "в")
    assert last.context.split("\n") == [
        'ПКУ › Підрозділ 10 › п. 16-1 › пп. 1.3 › пп. 1 › пп. "в"',
        "Підрозділ 10. Інші положення",
        "16-1. Встановлюється військовий збір.",
        "1.3. Ставка збору становить:",
        "1) для платників:",
    ]


def test_introduction_alone_is_not_a_chunk():
    long_item = "1) " + "слово " * 100
    result = chunk(*HEADINGS, LIST[0], long_item, max_chars=300)
    assert texts(result) == [long_item.strip()]
    assert LIST[0] in result[0].context


def test_full_sentence_above_a_list_keeps_its_own_chunk():
    sentence = "291.6. Платник може змінити групу."
    result = chunk(*HEADINGS, sentence, "291.6.1. " + "слово " * 100, max_chars=300)
    assert result[0].text == sentence


def test_long_introduction_is_shortened_in_the_context():
    intro = "291.4. Початок " + "слово " * 200 + "за таких умов:"
    result = chunk(*HEADINGS, intro, "1) " + "слово " * 300, max_chars=1000)
    line = result[-1].context.split("\n")[-1]
    assert line.startswith("291.4. Початок")
    assert line.endswith("за таких умов:")
    assert len(line) <= INTRO_CHARS + 3
    assert result[0].text == intro  # The full wording is still available


def test_repealed_blocks_front_matter_and_signature_are_left_out():
    result = chunk(
        "ПОДАТКОВИЙ КОДЕКС УКРАЇНИ",
        *HEADINGS,
        "291.4. Групи:",
        "1) виключено;",
        "2) друга.",
        "291.5. Виключено.",
        "Стаття 292. {Статтю 292 виключено на підставі Закону № 71-VIII від 28.12.2014 }",
        max_chars=1000,
    )
    assert texts(result) == ["291.4. Групи:\n2) друга."]


def test_article_without_points_is_a_chunk():
    [result] = chunk("Стаття 1. Сфера дії", "Цей Закон регулює відносини.", max_chars=1000)
    assert result.article == "1"
    assert result.text == "Стаття 1. Сфера дії\nЦей Закон регулює відносини."


def test_repeated_point_numbers_make_separate_chunks():
    result = chunk("Підрозділ 2. ПДВ", "71. Перший.", "71. Другий.", max_chars=1000)
    assert texts(result) == ["71. Перший.", "71. Другий."]
    assert len({c.chunk_id for c in result}) == 2


def test_block_longer_than_the_limit_is_not_lost():
    long_point = "291.1. " + "слово " * 100 + "кінець."
    assert texts(chunk(*HEADINGS, long_point, max_chars=100)) == [long_point]
