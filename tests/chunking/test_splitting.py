import pytest

from tax_rag.chunking.splitting import split_text


def test_short_text_is_not_split():
    assert split_text("Один рядок.", 100, 10) == ["Один рядок."]


def test_lines_are_kept_whole():
    text = "\n".join(["а" * 40, "б" * 40, "в" * 40])
    assert split_text(text, 90, 0) == [f"{'а' * 40}\n{'б' * 40}", "в" * 40]


def test_next_part_repeats_the_last_whole_sentence():
    text = "Перше речення абзацу. Друге речення.\nТретє речення стоїть окремо."
    assert split_text(text, 45, 20) == [
        "Перше речення абзацу. Друге речення.",
        "Друге речення.\nТретє речення стоїть окремо.",
    ]


def test_sentence_longer_than_the_overlap_is_not_repeated():
    text = "Перше досить довге речення.\nДруге досить довге речення."
    assert split_text(text, 40, 10) == text.split("\n")


def test_abbreviations_do_not_end_a_sentence():
    text = "Відповідно до ст. 5 Закону ставка за куб. метр деревини зростає. Наступне речення."
    assert split_text(text, 70, 0) == [text[:64], "Наступне речення."]


def test_long_sentence_is_cut_between_words_with_overlap():
    text = " ".join(f"слово{n}" for n in range(60))
    parts = split_text(text, 100, 30)
    assert all(len(part) <= 100 for part in parts)
    assert all(part in text for part in parts)
    assert all(word.startswith("слово") for part in parts for word in part.split())
    for left, right in zip(parts, parts[1:], strict=False):
        assert right.split()[0] in left.split()


def test_word_longer_than_the_limit_is_still_split():
    assert "".join(split_text("а" * 250, 100, 0)) == "а" * 250


def test_overlap_must_be_smaller_than_the_part():
    with pytest.raises(ValueError, match="overlap_chars"):
        split_text("текст", 10, 10)
