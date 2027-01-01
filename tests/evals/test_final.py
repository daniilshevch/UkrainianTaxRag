import json

import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings.files import text_hash, write_vectors
from tax_rag.evals import final as command
from tax_rag.parsing.blocks import write_records

HEADER = "Question_ID,Domain,N_Pages,Question,A,B,C,D,E,F,Correct_Answer,Doc_ID,Page_Num\n"


@pytest.fixture
def project(monkeypatch, tmp_path):
    """Two documents with one question each. The model is replaced."""
    monkeypatch.chdir(tmp_path)
    chunks = [
        Chunk(chunk_id=d, doc_id=d, block_ids=("b",), context="", text=text, path=(), page=1)
        for d, text in (("x.pdf", "ставка роялті"), ("y.pdf", "тривалість гри"))
    ]
    vectors = {text_hash(c): v for c, v in zip(chunks, np.eye(2), strict=True)}
    for config in (command.OLD, command.NEW):
        write_records(chunks, tmp_path / f"data/chunks/small_{config}.jsonl")
        path = tmp_path / f"data/embeddings/fake_m/small_{config}.parquet"
        write_vectors(path, chunks, vectors, "fake:m")
    rows = (
        "0,d,1,Яка ставка?,роялті,2,3,4,5,6,A,x.pdf,1\n"
        "1,d,1,Яка тривалість?,гри,2,3,4,5,6,A,y.pdf,1\n"
    )
    (tmp_path / "q.csv").write_text(HEADER + rows, encoding="utf-8")

    class FakeEmbedder:
        def embed_query(self, text):
            return [1.0, 0.0] if "ставка" in text else [0.0, 1.0]

    monkeypatch.setenv("RAG_EMBEDDINGS", "fake:m")
    monkeypatch.setenv("RAG_EMBEDDINGS_PRICE", "2")
    monkeypatch.setenv("RAG_BUDGET", "1")
    monkeypatch.setattr(command, "init_embeddings", lambda model: FakeEmbedder())
    monkeypatch.setattr(command, "token_counter", lambda model: len)
    monkeypatch.setattr(command.truststore, "inject_into_ssl", lambda: None)
    return tmp_path


def test_every_step_is_measured_in_both_modes(project):
    command.main(["--split", "test", "--dataset", "small", "--questions", "q.csv", "--pay"])
    text = (project / "results/final.jsonl").read_text(encoding="utf-8")
    runs = [json.loads(line) for line in text.splitlines()]
    assert len(runs) == 2 * len(command.STEPS)
    assert {run["dataset"] for run in runs} == {"unlp-2026-test"}
    assert {(run["questions"], run["questions_with_answer"]) for run in runs} == {(1, 1)}
    for run in runs:
        assert run["metrics"]["page recall@8000 chars"] == 1
        assert run["metrics"]["answer recall@8000 chars"] == 1
    assert "?" not in text and ".pdf" not in text  # Nothing from the questions


def test_nothing_is_measured_without_vectors(project):
    command.main(["--split", "test", "--dataset", "small", "--questions", "q.csv"])
    assert not (project / "results").exists()
