import pytest
from pdf_builder import make_pdf

from tax_rag.parsing.pdf_pages import NoTextError, clean_pages, read_pages


def test_pages_keep_their_order_and_lines():
    source = make_pdf(["First line", "Second line"], [], ["Third page"])
    assert read_pages(source) == ["First line\nSecond line", "", "Third page"]


def test_file_without_text_is_an_error():
    with pytest.raises(NoTextError):
        read_pages(make_pdf([], []))


def test_page_numbers_are_removed():
    pages = ["ПРАВИЛА\nзмагань", "2\nРозділ перший", "3\nРозділ другий", "4"]
    assert clean_pages(pages) == ["ПРАВИЛА\nзмагань", "Розділ перший", "Розділ другий", ""]


def test_single_number_on_the_first_line_stays():
    pages = ["10\nбалів", "Текст", "Текст", "Текст"]
    assert clean_pages(pages)[0] == "10\nбалів"


def test_spaces_and_empty_lines_are_cleaned():
    assert clean_pages(["Перший  рядок \r\n \r\nдругий\xa0рядок"]) == ["Перший рядок\nдругий рядок"]


def test_word_split_at_the_line_end_is_joined_if_it_is_known():
    pages = ["Псевдомембранозний коліт", "псевдомембра\ufffeнозний"]
    assert clean_pages(pages)[1] == "псевдомембранозний"


def test_hyphen_of_a_compound_word_stays():
    pages = ["шлунково\ufffeкишковий, будь-який, будьякий", "будь\ufffeякий"]
    assert clean_pages(pages) == ["шлунково-кишковий, будь-який, будьякий", "будь-який"]


def test_symbol_font_characters_are_readable():
    assert clean_pages(["\uf02d виразка; і\uf02fабо 8\uf0b48"]) == ["- виразка; і/або 8×8"]
