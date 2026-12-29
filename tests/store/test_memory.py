import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.store.memory import MemoryStore


def chunks(count: int) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"c{n}", doc_id="doc", block_ids=("b",), context="", text="т", path=())
        for n in range(count)
    ]


def store(*vectors) -> MemoryStore:
    return MemoryStore(chunks(len(vectors)), np.array(vectors))


def test_score_is_the_cosine_similarity():
    results = store((0, 1), (1, 1), (1, 0)).search((1, 0), k=3)
    assert [r.chunk.chunk_id for r in results] == ["c2", "c1", "c0"]
    assert [r.rank for r in results] == [1, 2, 3]
    assert [r.score for r in results] == pytest.approx([1, 1 / 2**0.5, 0])


def test_length_of_a_vector_does_not_matter():
    results = store((100, 100), (0.01, 0)).search((5, 0), k=2)
    assert [r.chunk.chunk_id for r in results] == ["c1", "c0"]


def test_equal_scores_keep_the_document_order():
    results = store(*[(1, 2)] * 20).search((1, 2), k=3)
    assert [r.chunk.chunk_id for r in results] == ["c0", "c1", "c2"]


def test_k_may_be_larger_than_the_store():
    assert len(store((1, 0), (0, 1)).search((1, 0), k=10)) == 2


@pytest.mark.parametrize("bad", [(0, 0), (float("nan"), 1), (float("inf"), 1)])
def test_broken_vectors_are_rejected(bad):
    with pytest.raises(ValueError, match="zero or contains"):
        store((1, 0), bad)
    with pytest.raises(ValueError, match="zero or contains"):
        store((1, 0)).search(bad, k=1)


def test_wrong_sizes_are_rejected():
    with pytest.raises(ValueError, match="3 chunks but 1 vectors"):
        MemoryStore(chunks(3), np.array([[1, 0]]))
    with pytest.raises(ValueError, match="non-empty"):
        MemoryStore([], np.empty((0, 2)))
    with pytest.raises(ValueError, match="the chunks have size 2"):
        store((1, 0)).search((1, 0, 0), k=1)  # Another embedding model
    with pytest.raises(ValueError, match="positive"):
        store((1, 0)).search((1, 0), k=0)
