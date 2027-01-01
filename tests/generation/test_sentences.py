import pytest

from tax_rag.generation.sentences import Support, check_sentences, split_sentences


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("Ставка 3% [1]. Подають щокварталу [2].", ["Ставка 3% [1].", "Подають щокварталу [2]."]),
        ("Ставка 3%. [1] Подають щокварталу. [2]", ["Ставка 3%. [1]", "Подають щокварталу. [2]"]),
        ("Ставка 3%.[1][2] Так!", ["Ставка 3%.[1][2]", "Так!"]),
        (
            "Це п. 291.4 ст. 291 ПКУ. Ліміт 3 млн. грн.",
            ["Це п. 291.4 ст. 291 ПКУ.", "Ліміт 3 млн. грн."],
        ),
        ("Діє до 01.01.2027 р. Потім ні.", ["Діє до 01.01.2027 р.", "Потім ні."]),
        (
            'Згідно з пп. "А" у м. Київ. «Так» означає згоду.',
            ['Згідно з пп. "А" у м. Київ.', "«Так» означає згоду."],
        ),
        (
            "Умови:\n- немає боргу [1]\n\n- є заява [2]",
            ["Умови:", "- немає боргу [1]", "- є заява [2]"],
        ),
        ("Так [1].\n[2]\n---", ["Так [1]."]),  # A line without words is not a sentence
        ("", []),
    ],
)
def test_split(text, sentences):
    assert split_sentences(text) == sentences


def test_support_of_each_sentence():
    checked = check_sentences(
        "Ставка 3% [1]. Подають щомісяця [2]. Можна онлайн. Так [1][2].", proven={1}
    )
    assert [(s.text, s.support) for s in checked] == [
        ("Ставка 3% [1].", Support.PROVEN),
        ("Подають щомісяця.", Support.FAILED),
        ("Можна онлайн.", Support.UNMARKED),
        ("Так [1].", Support.PROVEN),  # One valid quote is enough
    ]
