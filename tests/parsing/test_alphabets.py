import pytest

from tax_rag.parsing.alphabets import fix_mixed_alphabets


# Latin letters are written as escapes: in the editor they look the same as Cyrillic ones.
@pytest.mark.parametrize(
    ("mixed", "fixed"),
    [
        ("л\u0069кування", "лікування"),
        ("п\u0070одовжують", "продовжують"),
        ("\u0043тарт", "Старт"),
        ("ус\u0069х", "усіх"),  # All letters exist in both alphabets
        ("здоров’\u0069в", "здоров’ів"),
        ("\u0406V", "IV"),  # Cyrillic І in a Roman number
        ("\u0425\u0406V", "XIV"),
        ("\u0421max", "Cmax"),  # Cyrillic С in a Latin word
        ("\u041dаemophilus", "Haemophilus"),
        ("швидко \u0069 точно", "швидко і точно"),
    ],
)
def test_mixed_word_gets_one_alphabet(mixed, fixed):
    assert fix_mixed_alphabets(mixed) == fixed


@pytest.mark.parametrize(
    "text",
    ["лікування", "Cmax та pH", "Helicobacter pylori", "аспеs", "\u0410C\u0415", "п. i в таблиці"],
)
def test_other_text_is_not_changed(text):
    assert fix_mixed_alphabets(text) == text
