import re
from datetime import date

import pytest

from tax_rag.parsing.blocks import Block
from tax_rag.parsing.notes import separate_notes
from tax_rag.parsing.rada_html import Paragraph
from tax_rag.parsing.structure import build_blocks


def build(*texts: str | Paragraph) -> list[Block]:
    paragraphs = [
        Paragraph(item, f"n{index}") if isinstance(item, str) else item
        for index, item in enumerate(texts)
    ]
    return build_blocks(
        separate_notes(paragraphs),
        doc_id="2755-17",
        title="ПКУ",
        revision_date=date(2026, 12, 13),
    )


def paths(blocks: list[Block]) -> list[str]:
    return [" › ".join(block.path[1:]) for block in blocks]


def laws(block: Block) -> list[str]:
    return [a.law for note in block.notes for a in note.amendments]


def test_full_position_of_a_nested_item():
    block = build(
        "РОЗДІЛ XIV. СПЕЦІАЛЬНІ ПОДАТКОВІ РЕЖИМИ",
        "ГЛАВА 1. СПРОЩЕНА СИСТЕМА ОПОДАТКУВАННЯ",
        "Стаття 291. Загальні положення",
        "291.4. Суб'єкти господарювання поділяються на групи:",
        "4) четверта група:",
        "б) фізичні особи - підприємці",
    )[-1]
    assert block.path == (
        "ПКУ",
        "Розділ XIV",
        "Глава 1",
        "Ст. 291",
        "п. 291.4",
        "пп. 4",
        'пп. "б"',
    )
    assert (block.section, block.chapter, block.article) == ("XIV", "1", "291")
    assert (block.point, block.subpoints) == ("291.4", ("4", "б"))
    assert block.block_id == block.anchor == "n5"
    assert block.revision_date == date(2026, 12, 13)


def test_new_heading_closes_deeper_levels():
    blocks = build(
        "РОЗДІЛ XIX. ПРИКІНЦЕВІ ПОЛОЖЕННЯ",
        "1. Пункт",
        "РОЗДІЛ XX. ПЕРЕХІДНІ ПОЛОЖЕННЯ",
        "Підрозділ 9-1. Рентна плата",
        "1. Пункт",
        "Розділ XVIII-1. ПОСАДОВІ ОСОБИ",
    )
    assert paths(blocks) == [
        "Розділ XIX",
        "Розділ XIX › п. 1",
        "Розділ XX",
        "Розділ XX › Підрозділ 9-1",
        "Розділ XX › Підрозділ 9-1 › п. 1",
        "Розділ XVIII-1",
    ]


def test_indexed_articles_and_points():
    blocks = build("Стаття 39-1. Курси", "39-1.1. Текст", "39-1.1.1-2. Текст", "39-1.2. Текст")
    assert paths(blocks)[1:] == [
        "Ст. 39-1 › п. 39-1.1",
        "Ст. 39-1 › п. 39-1.1 › пп. 39-1.1.1-2",
        "Ст. 39-1 › п. 39-1.2",
    ]


def test_military_levy_numbers_belong_to_point_16_1():
    blocks = build(
        "Підрозділ 10. Інші перехідні положення",
        "16-1. Тимчасово встановлюється військовий збір.",
        "1.1. Платниками збору є:",
        "1) особи, визначені пунктом 162.1;",
        "1.2. Об’єктом оподаткування є:",
        "1) доходи;",
        "17. Інше положення",
    )
    assert paths(blocks)[2:] == [
        "Підрозділ 10 › п. 16-1 › пп. 1.1",
        "Підрозділ 10 › п. 16-1 › пп. 1.1 › пп. 1",
        "Підрозділ 10 › п. 16-1 › пп. 1.2",
        "Підрозділ 10 › п. 16-1 › пп. 1.2 › пп. 1",
        "Підрозділ 10 › п. 17",
    ]


def test_number_without_final_dot_needs_a_matching_parent():
    blocks = build(
        "Стаття 97. Погашення",
        "97.5. Текст",
        "97.6 У разі якщо суми",
        "2026 рік є базовим",
        "12.5 відсотка доходу",
    )
    assert paths(blocks) == ["Ст. 97", "Ст. 97 › п. 97.5", "Ст. 97 › п. 97.6"]
    assert blocks[-1].text == "97.6 У разі якщо суми\n2026 рік є базовим\n12.5 відсотка доходу"


def test_latin_letters_in_lists_become_cyrillic():
    blocks = build("Стаття 1. Назва", "1.1. Текст:", "a) перше", "б) друге")
    assert [block.subpoints for block in blocks[2:]] == [("а",), ("б",)]


def test_repeated_point_numbers_stay_separate_blocks():
    blocks = build("Підрозділ 2. ПДВ", "71. Перший", "71. Другий")
    assert [(b.point, b.block_id) for b in blocks[1:]] == [("71", "n1"), ("71", "n2")]


def test_table_rows_keep_their_columns():
    def cell(text, row, column):
        return Paragraph(text, table=0, row=row, cell=column)

    blocks = build(
        "215.3.1. пиво:",
        cell("Код", 0, 0),
        cell("Опис", 0, 1),
        cell("Ставка", 0, 2),
        cell("2203", 1, 0),
        cell("за 1 літр", 1, 2),
        cell("пива", 1, 2),
        cell("1) не пункт", 2, 1),
        "Примітка.",
    )
    assert [block.text.split("\n") for block in blocks] == [
        [
            "215.3.1. пиво:",
            "Код | Опис | Ставка",
            "2203 |  | за 1 літр пива",
            " | 1) не пункт",
            "Примітка.",
        ]
    ]


def test_signature_is_not_part_of_the_last_point():
    blocks = build(
        "Підрозділ 10. Інше", "77. Текст", Paragraph("Президент України", table=0, row=0, cell=0)
    )
    assert blocks[1].text == "77. Текст"
    assert blocks[2].path == ("ПКУ",)


ARTICLE = ("РОЗДІЛ I. НАЗВА", "Стаття 14. Визначення", "14.1. Терміни:", "14.1.18. термін")


@pytest.mark.parametrize(
    ("note", "target"),
    [
        ("Підпункт 14.1.18 пункту 14.1 статті 14 в редакції", "14.1.18"),
        ("Абзац перший пункту 14.1 статті 14 в редакції", "14.1"),
        ("Стаття 14 в редакції", "Стаття 14"),
        ("Пункт 14.1 статті 14 доповнено підпунктом 14.1.18 згідно із", "14.1.18"),
        ("До пункту 14.1 статті 14 включено підпункт 14.1.18 згідно із", "14.1.18"),
        # The target no longer exists, so the change belongs to its parent.
        ("Підпункт 14.1.20 пункту 14.1 статті 14 виключено на підставі", "14.1"),
        ("Підпункт 14.1.20 виключено на підставі", "14.1"),
        ("Статтю 15 виключено на підставі", "РОЗДІЛ I"),
        ("Щодо дії див. примітку, в редакції", "14.1.18"),
    ],
)
def test_note_goes_to_the_level_it_names(note, target):
    blocks = build(
        *ARTICLE, f"{{{note} Закону № 71-VIII від 28.12.2014}}".replace("із Закону", "із Законом")
    )
    [owner] = [block for block in blocks if block.notes]
    assert re.match(re.escape(target) + r"\.( |$)", owner.text)
    assert laws(owner) == ["71-VIII"]


REPEALED_NOTE = "{Статтю 125 виключено на підставі Закону № 71-VIII від 28.12.2014 }"


@pytest.mark.parametrize(
    ("texts", "repealed"),
    [
        ([f"Стаття 125. {REPEALED_NOTE}"], [True]),
        (["Стаття 14. Назва", "14.1.167. виключено;"], [False, True]),
        (["ГЛАВА 1 виключена."], [True]),
        (["17. Виключено."], [True]),
        # Only one paragraph was removed; the rest of the point is in force.
        (["53.1. {Абзац перший пункту 53.1 виключено}", "Текст абзацу другого"], [False]),
        (["174.5. {Абзац перший пункту 174.5 виключено}", "а) текст"], [False, False]),
        (["291.3. Текст", "{Абзац другий пункту 291.3 виключено}"], [False]),
    ],
)
def test_only_empty_points_are_repealed(texts, repealed):
    assert [block.repealed for block in build(*texts)] == repealed


def test_parts_of_an_article_in_an_ordinary_law():
    blocks = build(
        "Розділ II ПЛАТНИКИ",
        "Стаття 4. Платники єдиного внеску",
        "1. Платниками єдиного внеску є:",
        "1) роботодавці:",
        "а) підприємства",
        "2. Особи, зазначені у пункті 4, звільняються від сплати",
        "Розділ VIII ПРИКІНЦЕВІ ПОЛОЖЕННЯ",
        "1. Цей Закон набирає чинності:",
        "1) з 1 січня",
    )
    assert paths(blocks)[2:] == [
        "Розділ II › Ст. 4 › ч. 1",
        "Розділ II › Ст. 4 › ч. 1 › п. 1",
        'Розділ II › Ст. 4 › ч. 1 › п. 1 › пп. "а"',
        "Розділ II › Ст. 4 › ч. 2",
        "Розділ VIII",
        "Розділ VIII › п. 1",
        "Розділ VIII › п. 1 › пп. 1",
    ]
    assert (blocks[3].point, blocks[3].subpoints) == ("1", ("1",))  # Only labels differ
