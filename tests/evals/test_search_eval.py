import json

import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings.files import text_hash, write_vectors
from tax_rag.evals import search as command
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.parsing.blocks import write_records

HEADER = "Question_ID,Domain,N_Pages,Question,A,B,C,D,E,F,Correct_Answer,Doc_ID,Page_Num\n"


class FakeEmbedder:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.asked.append(text)
        return [1.0, 0.0] if "роялті" in text else [0.0, 1.0]


@pytest.fixture
def embedder(monkeypatch, tmp_path) -> FakeEmbedder:
    """Two one-page documents and one question about each. The model is replaced."""
    monkeypatch.chdir(tmp_path)
    chunks = [
        Chunk(chunk_id=d, doc_id=d, block_ids=("b",), context="", text=text, path=(), page=1)
        for d, text in (("x.pdf", "ставка роялті"), ("y.pdf", "тривалість гри"))
    ]
    write_records(chunks, tmp_path / "chunks.jsonl")
    vectors = {text_hash(c): v for c, v in zip(chunks, np.eye(2), strict=True)}
    write_vectors(tmp_path / "data/embeddings/fake_m/chunks.parquet", chunks, vectors, "fake:m")
    rows = (
        "0,d,1,Які роялті?,1,2,3,4,5,6,A,x.pdf,1\n1,d,1,Яка тривалість гри?,1,2,3,4,5,6,A,y.pdf,1\n"
    )
    (tmp_path / "q.csv").write_text(HEADER + rows, encoding="utf-8")
    fake = FakeEmbedder()
    monkeypatch.setenv("RAG_EMBEDDINGS", "fake:m")
    monkeypatch.setenv("RAG_EMBEDDINGS_PRICE", "2")
    monkeypatch.setenv("RAG_BUDGET", "1")
    monkeypatch.setattr(command, "init_embeddings", lambda model: fake)
    monkeypatch.setattr(command, "token_counter", lambda model: len)
    monkeypatch.setattr(command.truststore, "inject_into_ssl", lambda: None)
    return fake


def test_run_is_saved_with_its_settings_and_without_texts(embedder, tmp_path, capsys):
    command.main(["chunks.jsonl", "--questions", "q.csv", "--pay"])
    text = (tmp_path / "results/search.jsonl").read_text(encoding="utf-8")
    runs = [json.loads(line) for line in text.splitlines()]
    methods = ["bm25", "dense", "hybrid equal", "hybrid"]
    assert [run["config"]["method"] for run in runs] == methods * 2
    assert all(run["metrics"]["recall@1"] == 1 for run in runs)
    assert (runs[2]["config"]["rrf_k"], runs[3]["config"]["rrf_k"]) == (60, 10)
    assert runs[3]["config"]["weights"] == [0.6, 0.4]
    assert {run["config"]["query"] for run in runs} == {"question", "question + options"}
    assert [run.get("cost_usd", 0) > 0 for run in runs] == [True] + [False] * 7
    # The questions have no license, so nothing from them may reach the repository.
    assert "?" not in text and ".pdf" not in text
    assert "| hybrid | 1.000" in capsys.readouterr().out


def test_vectors_of_questions_are_paid_for_once(embedder):
    arguments = ["chunks.jsonl", "--questions", "q.csv", "--pay"]
    command.main(arguments)
    assert len(embedder.asked) == 2  # One dev question in two modes, test stays closed
    command.main(arguments)
    assert len(embedder.asked) == 2


def test_nothing_is_sent_without_pay(embedder, tmp_path):
    command.main(["chunks.jsonl", "--questions", "q.csv"])
    assert embedder.asked == []
    assert not (tmp_path / "results").exists()


def test_saved_questions_are_cleaned_and_found_again(tmp_path):
    path, fake = tmp_path / "q.parquet", FakeEmbedder()
    saved = SavedQuestions(path, "fake:m")
    texts = saved.missing(["  лiкування ", "лікування", "роялті"])  # The first has a Latin "i"
    assert texts == ["лікування", "роялті"]
    saved.add(texts, fake)
    again = SavedQuestions(path, "fake:m")
    assert again.missing(["роялті"]) == []
    assert again.embed_query("роялті").tolist() == [1, 0]
