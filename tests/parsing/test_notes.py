from datetime import date

import pytest

from tax_rag.parsing.blocks import ChangeKind
from tax_rag.parsing.notes import parse_note, separate_notes
from tax_rag.parsing.rada_html import Paragraph

AMENDED, REWORDED = ChangeKind.AMENDED, ChangeKind.REWORDED
ADDED, REPEALED = ChangeKind.ADDED, ChangeKind.REPEALED


def changes(text: str) -> list[tuple[ChangeKind, str]]:
    return [(a.kind, a.law) for a in parse_note(text).amendments]


def test_note_with_several_kinds_of_changes():
    note = parse_note(
        "{Підпункт 1 пункту 291.4 статті 291 із змінами, внесеними згідно із Законом "
        "№ 71-VIII від 28.12.2014; в редакції Законів № 540-IX від 30.03.2020, "
        "№ 466-IX від 16.01.2020; із змінами, внесеними згідно із Законом "
        "№ 1017-IX від 02.12.2020 }"
    )
    assert [(a.kind, a.law) for a in note.amendments] == [
        (AMENDED, "71-VIII"),
        (REWORDED, "540-IX"),
        (REWORDED, "466-IX"),
        (AMENDED, "1017-IX"),
    ]
    assert note.amendments[0].law_date == date(2014, 12, 28)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "{Статтю 125 виключено на підставі Закону № 71-VIII від 28.12.2014 }",
            [(REPEALED, "71-VIII")],
        ),
        (
            "{До пункту 14.1 включено підпункт згідно із Законом № 3609-VI від 07.07.2011}",
            [(ADDED, "3609-VI")],
        ),
        (
            "{Пункт 2 втратив чинність на підставі Закону № 5203-VI від 06.09.2012 }",
            [(REPEALED, "5203-VI")],
        ),
        (
            "{у пункті 6 виключено слова і цифри на підставі Закону № 1166-VII від 27.03.2014}",
            [(AMENDED, "1166-VII")],
        ),
        (
            '{У тексті Кодексу слова "рад" виключено згідно із Законом № 2330-IX від 21.06.2022 }',
            [(AMENDED, "2330-IX")],
        ),
        (
            "{Пункт 1 в редакції Закону № 1-IX від 01.01.2020 з урахуванням змін, "
            "внесених Законом № 2-IX від 02.02.2020}",
            [(REWORDED, "1-IX"), (AMENDED, "2-IX")],
        ),
    ],
)
def test_kind_of_change(text, expected):
    assert changes(text) == expected


@pytest.mark.parametrize(
    "tail",
    [
        "Законами № 1-IX від 01.01.2020 № 2-IX від 02.02.2020}",
        "Законами № 1-IX від 01.01.2020, 2-IX від 02.02.2020}",
        "Законом Законом № 1-IX від 01.01.2020 та № 2-IX від 02.02.2020}",
        "Законами № 1-IX від 01.01.2020 - застосовуються з 1 січня, № 2-IX від 02.02.2020}",
        "Законами № 1-IX від 01.01.2020 - див. пункт 1 Закону № 9-IX від 09.09.2020, "
        "№ 2-IX від 02.02.2020}",
    ],
)
def test_inconsistent_law_lists(tail):
    text = "{Пункт 1 із змінами, внесеними згідно із " + tail
    assert changes(text) == [(AMENDED, "1-IX"), (AMENDED, "2-IX")]


def test_mentioned_law_is_not_an_amendment():
    text = "{Щодо дії пункту 1 див. пункт 2 розділу II Закону № 2120-IX від 15.03.2022}"
    note = parse_note(text)
    assert note.amendments == ()
    assert note.text == text


def test_notes_are_attached_to_the_paragraph_before_them():
    result = separate_notes(
        [Paragraph("291.4. Текст", "n1"), Paragraph("{a}", "n2"), Paragraph("{b} {c}", "n3")]
    )
    assert [(p.paragraph.text, [n.text for n in p.notes]) for p in result] == [
        ("291.4. Текст", ["{a}", "{b}", "{c}"])
    ]


def test_note_inside_a_paragraph_keeps_the_text_around_it():
    [result] = separate_notes([Paragraph("200.11. {Щодо зупинення дії} Контролюючий орган", "n1")])
    assert result.paragraph == Paragraph("200.11. Контролюючий орган", "n1")
    assert [n.text for n in result.notes] == ["{Щодо зупинення дії}"]


def test_note_spanning_several_paragraphs_is_joined():
    result = separate_notes(
        [
            Paragraph("Преамбула"),
            Paragraph("{У тексті Кодексу:"),
            Paragraph('слова "а" замінено словами "б";'),
            Paragraph(
                'слова "в" замінено словами "г" згідно із Законом № 404-VII від 04.07.2013 }'
            ),
            Paragraph("Стаття 1. Сфера дії"),
        ]
    )
    assert [p.paragraph.text for p in result] == ["Преамбула", "Стаття 1. Сфера дії"]
    [note] = result[0].notes
    assert [a.law for a in note.amendments] == ["404-VII"]


def test_note_that_is_never_closed_does_not_swallow_the_text():
    # Article 267 of the real code.
    result = separate_notes(
        [
            Paragraph("267.2.1. Об'єкти оподаткування"),
            Paragraph(
                "{Абзац перший із змінами, внесеними згідно із Законом № 1791-VIII від 20.12.2016"
            ),
            Paragraph("Така вартість визначається"),
            Paragraph("{Абзац другий в редакції Закону № 1797-VIII від 21.12.2016 }"),
        ]
    )
    assert [p.paragraph.text for p in result] == [
        "267.2.1. Об'єкти оподаткування",
        "Така вартість визначається",
    ]
    assert [p.notes[0].amendments[0].law for p in result] == ["1791-VIII", "1797-VIII"]


def test_note_before_any_text_goes_to_the_first_paragraph():
    [result] = separate_notes([Paragraph("{a}"), Paragraph("Текст"), Paragraph("{b}")])
    assert [n.text for n in result.notes] == ["{a}", "{b}"]
