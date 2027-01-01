import pytest

from tax_rag.generation.quotes import find_quote

TEXT = (
    "293.3. Відсоткова ставка єдиного податку встановлюється у розмірі:\n"
    "1) 3 відсотки доходу - у разі сплати податку на додану вартість;\n"
    '2) 5 відсотків доходу. Обсяг не перевищує 110 000 гривень (суб\'єкти "групи").'
)


def test_the_original_wording_is_returned():
    assert find_quote("3 відсотки доходу - у разі", TEXT) == "3 відсотки доходу - у разі"


@pytest.mark.parametrize(
    ("quote", "original"),
    [
        ("встановлюється  у розмірі: 1) 3 відсотки", "встановлюється у розмірі:\n1) 3 відсотки"),
        ("3 ВІДСОТКИ доходу — у разі", "3 відсотки доходу - у разі"),
        ("гривень (суб’єкти «групи»)", 'гривень (суб\'єкти "групи")'),
        ("«5 відсотків доходу.»", "5 відсотків доходу"),
        ("…у разі сплати податку...", "у разі сплати податку"),
    ],
)
def test_typography_may_differ(quote, original):
    assert find_quote(quote, TEXT) == original


@pytest.mark.parametrize(
    "quote",
    [
        "4 відсотки доходу - у разі",  # Another number
        "3 відсотки доходу ... на додану вартість",  # Words are left out
        "ставка єдиного податку становить у розмірі",  # Another word
        "не перевищує 110 00",  # Ends inside a number
        "10 000 гривень (суб'єкти",  # Starts inside "110"
        "єдиного податку",  # Too short to prove anything
        "",
        "...",
    ],
)
def test_a_changed_quote_is_not_found(quote):
    assert find_quote(quote, TEXT) is None


def test_a_later_place_is_used_if_the_first_is_inside_a_word():
    assert find_quote("5 грн на місяць", "15 грн на місяць, 5 грн на місяць") == "5 грн на місяць"
    assert find_quote("5 грн на місяць", "15 грн на місяць") is None
