import json

import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings.files import text_hash, write_vectors
from tax_rag.evals import rerankers as command
from tax_rag.evals.final import Measured
from tax_rag.evals.rerank_scores import scores_path
from tax_rag.parsing.blocks import write_records
from tax_rag.rerank.saved import SavedScores
from tax_rag.retrieval.results import SearchResult

HEADER = "Question_ID,Domain,N_Pages,Question,A,B,C,D,E,F,Correct_Answer,Doc_ID,Page_Num\n"


class LongestFirst:
    def score(self, query, texts):
        return [len(text) for text in texts]


def make_chunk(name, text, page=1):
    return Chunk(
        chunk_id=name, doc_id="x.pdf", block_ids=("b",), context="", text=text, path=(), page=page
    )


def test_only_the_first_candidates_are_ordered_by_the_model():
    texts = ["a", "bbb", "cc", "dddddd", "eeeee"]
    results = [
        SearchResult(chunk=make_chunk(t, t), rank=rank, score=0.0)
        for rank, t in enumerate(texts, start=1)
    ]
    ordered = command.rerank_first("q", results, LongestFirst(), 3)
    assert [r.chunk.text for r in ordered] == ["bbb", "cc", "a", "dddddd", "eeeee"]
    assert [r.rank for r in ordered] == [1, 2, 3, 4, 5]


def test_values_per_question_average_into_the_metrics():
    measured = Measured([1, 4, 11, None], np.array([1, 1, 0, 0]), np.array([1]))
    values = command.per_question(measured)
    assert values["recall@1"].tolist() == [True, False, False, False]
    assert values["mrr@10"].tolist() == [1, 0.25, 0, 0]


@pytest.fixture
def project(monkeypatch, tmp_path):
    """One question. The search puts the wrong page first, the reranker the right one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_EMBEDDINGS", "fake:m")
    monkeypatch.setattr(command, "split_documents", lambda questions: {"x.pdf": "dev"})
    chunks = [make_chunk("1", "ставка ставка", 1), make_chunk("2", "роялті, ставка та інше", 2)]
    write_records(chunks, tmp_path / "small.jsonl")
    vectors = {text_hash(c): v for c, v in zip(chunks, np.eye(2), strict=True)}
    write_vectors(tmp_path / "data/embeddings/fake_m/small.parquet", chunks, vectors, "fake:m")
    row = "0,d,2,Яка ставка?,роялті,2,3,4,5,6,A,x.pdf,2\n"
    (tmp_path / "q.csv").write_text(HEADER + row, encoding="utf-8")

    class Vectors:
        def __init__(self, path, model):
            pass

        def embed_query(self, text):
            return [1.0, 0.0]

    monkeypatch.setattr(command, "SavedQuestions", Vectors)
    return tmp_path


def test_search_alone_and_the_reranker_are_measured_in_both_modes(project):
    path = scores_path(project / "data/rerank", "local:a/b@1", project / "small.jsonl")
    scores = SavedScores(path, LongestFirst())
    question = command.read_questions(project / "q.csv")[0]
    for query in (question.text, question.text_with_options):
        scores.score(query, ["ставка ставка", "роялті, ставка та інше"])
    command.main(["small.jsonl", "--rerankers", "local:a/b@1", "--questions", "q.csv"])

    text = (project / "results/rerankers.jsonl").read_text(encoding="utf-8")
    runs = [json.loads(line) for line in text.splitlines()]
    assert [(r["config"]["reranker"], r["config"]["query"]) for r in runs] == [
        ("none", "question"),
        ("local:a/b@1", "question"),
        ("none", "question + options"),
        ("local:a/b@1", "question + options"),
    ]
    assert runs[0]["metrics"]["recall@1"] == 0
    assert runs[1]["metrics"]["recall@1"] == 1
    change = next(c for c in runs[0]["changes"] if c["metric"] == "mrr@10")
    assert (change["change"], change["low"], change["high"]) == (0.5, 0.5, 0.5)
    assert "ставка" not in text and ".pdf" not in text  # Nothing from the questions


def test_only_questions_of_the_chosen_split_are_measured(project, monkeypatch):
    row = "1,d,2,Яка ставка?,роялті,2,3,4,5,6,A,y.pdf,2\n"  # In dev, without any scores
    with (project / "q.csv").open("a", encoding="utf-8") as file:
        file.write(row.replace("ставка", "тривалість"))
    monkeypatch.setattr(command, "split_documents", lambda q: {"x.pdf": "test", "y.pdf": "dev"})
    path = scores_path(project / "data/rerank", "local:a/b@1", project / "small.jsonl")
    scores = SavedScores(path, LongestFirst())
    question = command.read_questions(project / "q.csv")[0]
    for query in (question.text, question.text_with_options):
        scores.score(query, ["ставка ставка", "роялті, ставка та інше"])
    arguments = ["small.jsonl", "--rerankers", "local:a/b@1", "--questions", "q.csv"]
    command.main([*arguments, "--split", "test"])

    lines = (project / "results/rerankers.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["dataset"] for line in lines} == {"unlp-2026-test"}
    assert {json.loads(line)["questions"] for line in lines} == {1}


def test_a_missing_score_is_an_error(project):
    with pytest.raises(KeyError, match="no saved score"):
        command.main(["small.jsonl", "--rerankers", "local:a/b@1", "--questions", "q.csv"])
