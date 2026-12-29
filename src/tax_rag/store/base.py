"""What a vector store must be able to do."""

from collections.abc import Sequence
from typing import Protocol

from tax_rag.retrieval.results import SearchResult


class VectorStore(Protocol):
    """One collection of chunks with vectors of one embedding model.

    The collection is chosen when the store is created, as in `BM25Retriever`. This way
    both searches of a hybrid always see the same chunks.
    """

    def search(self, vector: Sequence[float], k: int) -> list[SearchResult]:
        """Return the `k` nearest chunks. The score is the cosine similarity."""
        ...
