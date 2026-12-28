import pytest

from tax_rag.parsing.normalize import normalize_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Стаття 39 - 1 . Особливості", "Стаття 39-1. Особливості"),
        ("39 - 1 .1. Для цілей", "39-1.1. Для цілей"),
        ("19 - 1 .1.53 - 2 . повідомляють", "19-1.1.53-2. повідомляють"),
        ("14.1.1 - 1 . адміністрування", "14.1.1-1. адміністрування"),
        ("підпунктів 141.9 - 1.2.15 і 141.9 - 1.3", "підпунктів 141.9-1.2.15 і 141.9-1.3"),
        ("статтями 369, 369 - 2 Кримінального", "статтями 369, 369-2 Кримінального"),
        ("пункту 9 - 27 розділу XXI", "пункту 9-27 розділу XXI"),
        ("Розділ XVIII - 1 . ПОСАДОВІ", "Розділ XVIII-1. ПОСАДОВІ"),
    ],
)
def test_lost_superscripts_become_indexes(raw, expected):
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "у 2012 - 2015 роках",
        "до статей 144 - 146 та 148",
        "у підпунктах 54.3.1 - 54.3.6 пункту 54.3",
        "пунктами 252.7 - 252.17 цієї статті",
        "Понад 0,1 - 1 (включно)",
        "Понад 1 - 10 (включно)",
        "0,0001 - 0,001 (включно)",
        "згідно з УКТ ЗЕД 2204 29 - 2204 30",
        "особа - резидент",
    ],
)
def test_ranges_rates_and_dashes_are_untouched(text):
    assert normalize_text(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("До п ункту 14.1", "До пункту 14.1"),
        ("П ідпункт 14.1.213", "Підпункт 14.1.213"),
        ("Підп ункт 1", "Підпункт 1"),
        ("С таттю 115 виключено", "Статтю 115 виключено"),
        ("на підставі З акону", "на підставі Закону"),
        ("з а бзацом першим", "з абзацом першим"),
    ],
)
def test_split_words_are_joined(raw, expected):
    assert normalize_text(raw) == expected


def test_single_letter_words_stay_separate():
    text = "з пункту 1 і статті 2, а також у разі"
    assert normalize_text(text) == text


def test_whitespace_and_space_before_punctuation():
    assert normalize_text("  від\n 28.12.2014\xa0; в редакції ") == "від 28.12.2014; в редакції"
