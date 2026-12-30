import pytest

from tax_rag.retrieval.lemmas import lemmatize


@pytest.mark.parametrize(
    "forms",
    [
        "податок податку податком податки податків",
        "внесок внеску внесків",
        "дохід доходу доходів",
        "група групи груп",
        "обов'язок обов’язку",
    ],
)
def test_forms_of_a_word_become_the_same(forms):
    assert len(set(lemmatize(forms))) == 1


def test_different_words_stay_different():
    assert lemmatize("податок платник") == ["податок", "платник"]


def test_numbers_stay_as_they_are():
    assert lemmatize("п. 291.4 ст. 39-1") == ["п", "291.4", "ст", "39-1"]
