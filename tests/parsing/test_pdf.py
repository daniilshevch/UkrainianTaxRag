from tax_rag.parsing.pdf import build_blocks, find_title, join_lines


def test_wrapped_lines_become_one_paragraph():
    lines = [
        "Пацієнтам, які потребують вищих доз, призначають",
        "таблетки, що містять 25 мг.",
        "Добова доза не повинна перевищувати 100 мг.",
    ]
    assert join_lines(lines, width=50) == [f"{lines[0]} {lines[1]}", lines[2]]


def test_full_line_continues_even_before_a_capital_letter():
    lines = ["Змагання проводить Національна федерація самбо", "України в установленому порядку."]
    assert join_lines(lines, width=48) == [" ".join(lines)]


def test_numbered_and_bulleted_items_are_separate():
    lines = ["5. Мета змагань:", "- розвиток спорту;", "- визначення призерів.", "а) перший;"]
    assert join_lines(lines, width=20) == lines


def test_dash_inside_a_sentence_does_not_start_an_item():
    lines = ["Правила розроблено міжнародною федерацією самбо", "– далі Правила ФІАС."]
    assert join_lines(lines, width=48) == [" ".join(lines)]


def test_number_continues_an_unfinished_sentence():
    lines = ["Команда не підлягає покаранню протягом", "2 років.", "15 балів отримує переможець."]
    assert join_lines(lines, width=60) == [f"{lines[0]} {lines[1]}", lines[2]]


def test_sentence_in_a_narrow_column_is_joined():
    lines = [
        "Перемагає атлет, який",
        "подолав найбільшу",
        "дистанцію.",
        "Суддя знаходиться на",
        "лінії.",
    ]
    assert join_lines(lines, width=75) == [
        "Перемагає атлет, який подолав найбільшу дистанцію.",
        "Суддя знаходиться на лінії.",
    ]


def test_blocks_know_their_page_and_document():
    pages = ["ПРАВИЛА\nспортивних змагань з го", "", "1. Перше.\n2. Друге."]
    blocks = build_blocks(pages, doc_id="go.pdf")
    assert [(b.block_id, b.page, b.text) for b in blocks] == [
        ("p1-1", 1, "ПРАВИЛА спортивних змагань з го"),
        ("p3-1", 3, "1. Перше."),
        ("p3-2", 3, "2. Друге."),
    ]
    assert {b.path for b in blocks} == {("ПРАВИЛА спортивних змагань з го",)}
    assert all(b.doc_id == "go.pdf" and b.point is None for b in blocks)


def test_title_skips_the_approval_and_ends_before_the_content():
    page = (
        "ЗАТВЕРДЖУЮ\nЗаступник Міністра\nІНСТРУКЦІЯ\nдля застосування\nБАКЛОФЕН\nСклад:\n1 таблетка"
    )
    assert find_title([page]) == "ІНСТРУКЦІЯ для застосування БАКЛОФЕН"


def test_document_without_a_known_title_has_no_path():
    pages = ["ЗАТВЕРДЖУЮ\nЗаступник Міністра"]
    assert find_title(pages) == ""
    assert build_blocks(pages, doc_id="a.pdf")[0].path == ()
    assert find_title([""]) == ""
