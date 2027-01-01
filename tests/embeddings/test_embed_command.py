from pathlib import Path

import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings import __main__ as command
from tax_rag.embeddings.embed import Text, embed_batch, make_batches
from tax_rag.embeddings.files import load_vectors
from tax_rag.parsing.blocks import write_records


class FakeEmbedder:
    def __init__(self, fail_on: str | None = None) -> None:
        self.sent: list[str] = []
        self.fail_on = fail_on

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail_on in texts:
            raise ConnectionError
        self.sent += texts
        return [[len(text), 1.0] for text in texts]


@pytest.fixture
def embedder(monkeypatch, tmp_path) -> FakeEmbedder:
    """No network and no real key: the model and its tokenizer are replaced."""
    fake = FakeEmbedder()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_EMBEDDINGS", "fake:model")
    monkeypatch.setenv("RAG_EMBEDDINGS_PRICE", "2")
    monkeypatch.setenv("RAG_BUDGET", "1")
    monkeypatch.setattr(command, "init_embeddings", lambda model: fake)
    monkeypatch.setattr(command, "token_counter", lambda model: lambda text: len(text.split()))
    monkeypatch.setattr(command.truststore, "inject_into_ssl", lambda: None)
    return fake


def save_chunks(name: str, *texts: str) -> list[Chunk]:
    chunks = [
        Chunk(chunk_id=f"{name}{n}", doc_id="d", block_ids=("b",), context="", text=text, path=())
        for n, text in enumerate(texts)
    ]
    write_records(chunks, Path(f"{name}.jsonl"))
    return chunks


def test_nothing_is_sent_without_pay(embedder, tmp_path, capsys):
    save_chunks("law", "один два", "три")
    command.main(["law.jsonl"])
    assert embedder.sent == []
    assert not (tmp_path / "data").exists()
    output = capsys.readouterr().out
    assert "Tokens: 3, price: $0.0000" in output
    assert "Nothing was sent" in output


def test_vectors_are_saved_and_not_paid_for_twice(embedder, tmp_path):
    chunks = save_chunks("old", "один", "два")
    command.main(["old.jsonl", "--pay"])
    path = tmp_path / "data/embeddings/fake_model/old.parquet"
    assert load_vectors(path, chunks, "fake:model").tolist() == [[4, 1], [3, 1]]

    # A new revision repeats one text and has one new text.
    chunks = save_chunks("new", "два", "чотири")
    command.main(["new.jsonl", "--pay"])
    assert embedder.sent == ["один", "два", "чотири"]
    vectors = load_vectors(path.with_name("new.parquet"), chunks, "fake:model")
    assert vectors.tolist() == [[3, 1], [6, 1]]


def test_paid_batches_survive_a_failure(embedder):
    save_chunks("law", "один", "два", "три")
    embedder.fail_on = "три"
    with pytest.raises(ConnectionError):
        command.main(["law.jsonl", "--pay", "--batch-tokens", "1"])
    embedder.fail_on = None
    command.main(["law.jsonl", "--pay"])
    assert embedder.sent == ["один", "два", "три"]


def test_batches_stay_under_the_limit():
    texts = [Text(str(n), "т", tokens) for n, tokens in enumerate([4, 4, 4, 20, 1])]
    sizes = [[t.tokens for t in batch] for batch in make_batches(texts, 10)]
    assert sizes == [[4, 4], [4], [20], [1]]  # A text over the limit goes alone


def test_incomplete_answer_is_an_error():
    class Broken:
        def embed_documents(self, texts):
            return [[1.0, 2.0]]

    with pytest.raises(RuntimeError, match="2 texts were sent"):
        embed_batch(Broken(), [Text("a", "а", 1), Text("b", "б", 1)])
