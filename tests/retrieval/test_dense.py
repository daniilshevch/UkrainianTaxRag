import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.store.memory import MemoryStore


class FakeEmbedder:
    """Knows two directions of meaning: the first is taxes, the second is medicine."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.questions.append(text)
        return [0.1, 1.0] if "лікування" in text else [1.0, 0.1]


def make_retriever() -> tuple[DenseRetriever, FakeEmbedder]:
    chunks = [
        Chunk(chunk_id=name, doc_id="doc", block_ids=("b",), context="", text="т", path=())
        for name in ("tax", "medicine")
    ]
    embedder = FakeEmbedder()
    return DenseRetriever(embedder, MemoryStore(chunks, np.eye(2))), embedder


def test_nearest_chunk_is_first():
    retriever, _ = make_retriever()
    assert [r.chunk.chunk_id for r in retriever.search("ставка", k=2)] == ["tax", "medicine"]


def test_question_is_repaired_before_the_model_sees_it():
    retriever, embedder = make_retriever()
    [result] = retriever.search("  лiкування ", k=1)  # Latin "i"
    assert embedder.questions == ["лікування"]
    assert result.chunk.chunk_id == "medicine"


def test_empty_question_does_not_call_the_model():
    retriever, embedder = make_retriever()
    assert retriever.search("  ", k=5) == []
    assert embedder.questions == []
