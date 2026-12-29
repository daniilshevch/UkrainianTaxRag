from tax_rag.chunking.other_laws import separate_other_laws
from tax_rag.parsing.notes import separate_notes
from tax_rag.parsing.rada_html import Paragraph
from tax_rag.parsing.structure import build_blocks


def separate(*texts: str) -> tuple[list[str], list[str]]:
    paragraphs = separate_notes(Paragraph(text, f"n{i}") for i, text in enumerate(texts))
    own, changes = separate_other_laws(build_blocks(paragraphs, doc_id="d", title="Закон"))
    return [b.text for b in own], [b.text for b in changes]


CHANGES = (
    "11. Внести зміни до таких законодавчих актів України:",
    "3) статтю 212-1 Кримінального кодексу України викласти в такій редакції:",
    "1. Умисне ухилення від сплати єдиного внеску",
    "2. Ті самі діяння",
)


def test_changes_end_at_the_next_point_by_number():
    before = ("Розділ VIII ПРИКІНЦЕВІ ПОЛОЖЕННЯ", "10. Визнати такими, що втратили чинність:")
    own, changes = separate(*before, *CHANGES, "12. Кабінету Міністрів України:")
    assert own == [*before, "12. Кабінету Міністрів України:"]
    assert changes == list(CHANGES)


def test_changes_end_with_the_section():
    own, changes = separate("Розділ VIII ПОЛОЖЕННЯ", *CHANGES, "Розділ IX ІНШЕ", "1. Норма.")
    assert own == ["Розділ VIII ПОЛОЖЕННЯ", "Розділ IX ІНШЕ", "1. Норма."]
    assert changes == list(CHANGES)


def test_changes_to_reports_and_old_wording_of_this_law_stay():
    texts = (
        "Розділ XX ПЕРЕХІДНІ ПОЛОЖЕННЯ",
        "1. Платник зобов’язаний внести зміни до податкової звітності.",
        "2. Норми пункту 64.5 цього Кодексу застосовуються в такій редакції:",
    )
    assert separate(*texts) == (list(texts), [])
