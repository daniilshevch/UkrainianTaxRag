"""An exact vector search in memory, for notebooks, tests and as a reference for pgvector."""

from collections.abc import Sequence

import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import SearchResult, make_results


class MemoryStore:
    """Compares the question with every chunk, so it never misses the nearest one."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Row `i` of `vectors` belongs to `chunks[i]`."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("vectors must be a non-empty table: one row per chunk")
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self._chunks = list(chunks)
        self._vectors = _to_unit_length(vectors)

    def search(self, vector: Sequence[float], k: int) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be positive")
        query = np.asarray(vector, dtype=np.float32)
        size = self._vectors.shape[1]
        if query.shape != (size,):
            raise ValueError(f"the question has shape {query.shape}, the chunks have size {size}")
        # For vectors of length 1 the dot product is the cosine similarity.
        scores = self._vectors @ _to_unit_length(query[np.newaxis])[0]
        # A stable sort keeps the document order for equal scores, so runs are repeatable.
        order = np.argsort(-scores, kind="stable")[:k]
        return make_results(self._chunks, scores, order)


def _to_unit_length(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    # A broken vector would not fail later: it would silently spoil the order of results.
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("a vector is zero or contains NaN or infinity")
    return vectors / lengths
