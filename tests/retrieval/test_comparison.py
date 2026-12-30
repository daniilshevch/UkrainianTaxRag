from contextlib import nullcontext

import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval import __main__ as command
from tax_rag.retrieval.comparison import compare, format_rows
from tax_rag.retrieval.results import SearchResult
from tax_rag.store.memory import MemoryStore


def chunk(name: str, text: str = "текст", **fields) -> Chunk:
    return Chunk(
        chunk_id=name,
        doc_id="doc",
        block_ids=("b",),
        context="",
        text=text,
        path=("ПКУ", f"п. {name}"),
        **fields,
    )


def ranking(names: str) -> list[SearchResult]:
    return [
        SearchResult(chunk=chunk(name), rank=rank, score=1)
        for rank, name in enumerate(names.split(), start=1)
    ]


def places(rows) -> dict[str, tuple]:
    return {row.chunk.chunk_id: row[1:] for row in rows}


def test_each_chunk_has_its_place_in_every_search():
    rows = compare(ranking("a b c"), ranking("c d a"), k=1)
    assert places(rows) == {"a": (1, 1, 3), "c": (2, 3, 1)}


def test_chunk_lost_by_the_hybrid_is_still_shown():
    # "x" is first in BM25, but two other chunks are found by both searches.
    rows = compare(ranking("x a b"), ranking("a b"), k=1)
    assert places(rows) == {"a": (1, 2, 1), "x": (3, 1, None)}
    lines = format_rows(rows, k=1).splitlines()
    assert lines[3] == "-" * 100
    assert lines[4].split()[:3] == ["3", "1", "-"]


def test_nothing_found():
    assert compare([], [], k=5) == []


def test_long_text_is_cut_and_page_is_shown():
    [row] = compare([SearchResult(chunk=chunk("a", "я" * 500, page=7), rank=1, score=1)], [], k=5)
    lines = format_rows([row], k=5).splitlines()
    assert lines[1].endswith("ПКУ › п. a, p. 7")
    assert len(lines[2]) <= 100 and lines[2].endswith("...")


@pytest.fixture
def fakes(monkeypatch):
    """Neither the database nor the model is real."""

    class FakeEmbedder:
        questions: list[str] = []

        def embed_query(self, text):
            self.questions.append(text)
            return [1.0, 0.0]

    class FakeStore(MemoryStore):
        def __init__(self, connection, collections, model):
            assert (collections, model) == (["law", "other"], "fake:model")
            super().__init__([chunk("a", "роялті"), chunk("b", "ставка")], np.eye(2))

        def chunks(self):
            return self._chunks

    monkeypatch.setenv("RAG_EMBEDDINGS", "fake:model")
    monkeypatch.setenv("RAG_EMBEDDINGS_PRICE", "2")
    monkeypatch.setenv("RAG_COLLECTIONS", "law,other")
    monkeypatch.setenv("RAG_DATABASE_URL", "postgresql://nowhere")
    monkeypatch.setattr(command.psycopg, "connect", lambda url: nullcontext())
    monkeypatch.setattr(command, "PostgresStore", FakeStore)
    embedder = FakeEmbedder()
    monkeypatch.setattr(command, "init_embeddings", lambda model: embedder)
    monkeypatch.setattr(command, "token_counter", lambda model: lambda text: 500)
    monkeypatch.setattr(command.truststore, "inject_into_ssl", lambda: None)
    return embedder


def test_command_pays_for_one_request(fakes, capsys):
    command.main(["ставка", "-k", "1"])
    output = capsys.readouterr().out
    assert fakes.questions == ["ставка"]
    assert "п. a" in output and "п. b" in output
    assert "Tokens: 500, price: $0.0010000" in output


@pytest.mark.parametrize("arguments", [["  "], ["ставка", "-k", "0"], ["ставка", "-k", "51"]])
def test_wrong_arguments_stop_before_paying(fakes, arguments):
    with pytest.raises(SystemExit):
        command.main(arguments)
    assert fakes.questions == []
