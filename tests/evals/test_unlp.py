from collections import Counter

from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents

HEADER = "Question_ID,Domain,N_Pages,Question,A,B,C,D,E,F,Correct_Answer,Doc_ID,Page_Num\n"


def question(doc_id: str, domain: str = "sport", page: int = 1) -> UnlpQuestion:
    return UnlpQuestion(
        question_id="0",
        domain=domain,
        text="Питання?",
        options={"A": "так", "B": "ні"},
        answer="A",
        doc_id=doc_id,
        page=page,
        n_pages=9,
    )


def chunk(doc_id: str, page: int) -> Chunk:
    return Chunk(
        chunk_id="c", doc_id=doc_id, block_ids=("b",), context="", text="т", path=(), page=page
    )


def test_reads_the_file(tmp_path):
    path = tmp_path / "questions.csv"
    path.write_text(
        HEADER + '7,sport,89,"Скільки, разів? ",один ,2,3,4,5,6,B,x.pdf,3\n', encoding="utf-8"
    )
    [found] = read_questions(path)
    assert (found.question_id, found.text, found.answer) == ("7", "Скільки, разів?", "B")
    assert (found.doc_id, found.page, found.n_pages) == ("x.pdf", 3, 89)
    assert found.text_with_options == "Скільки, разів?\nодин\n2\n3\n4\n5\n6"


def test_right_chunk_has_the_document_and_the_page():
    asked = question("x.pdf", page=3)
    assert asked.is_on_page(chunk("x.pdf", 3))
    assert not asked.is_on_page(chunk("x.pdf", 4))
    assert not asked.is_on_page(chunk("y.pdf", 3))
    assert asked.is_in_document(chunk("x.pdf", 4))


def test_split_halves_the_documents_of_each_domain():
    questions = [question(f"{domain}{n}", domain) for domain in ("a", "b") for n in range(10)]
    split = split_documents(questions)
    assert Counter((doc[0], part) for doc, part in split.items()) == {
        ("a", "dev"): 5,
        ("a", "test"): 5,
        ("b", "dev"): 5,
        ("b", "test"): 5,
    }


def test_split_does_not_depend_on_the_order_of_questions():
    questions = [question(f"doc{n}") for n in range(9) for _ in range(n + 1)]
    assert split_documents(questions) == split_documents(questions[::-1])


def test_large_documents_do_not_meet_in_one_half():
    counts = {"big1": 20, "big2": 20, "small1": 1, "small2": 1}
    split = split_documents([question(doc) for doc, count in counts.items() for _ in range(count)])
    assert split["big1"] != split["big2"]
    assert split["small1"] != split["small2"]
