"""Search by meaning: the question becomes a vector, and the store finds the nearest chunks."""

from typing import Protocol

from tax_rag.retrieval.results import SearchResult
from tax_rag.retrieval.tokens import clean_query
from tax_rag.store.base import VectorStore


class QueryEmbedder(Protocol):
    """The only part of a LangChain `Embeddings` model that search needs."""

    def embed_query(self, text: str) -> list[float]: ...


class DenseRetriever:
    """The model must be the one that made the vectors in the store."""

    def __init__(self, embedder: QueryEmbedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def search(self, query: str, k: int) -> list[SearchResult]:
        """Return the nearest chunks. There is always a nearest one, even if it is unrelated."""
        query = clean_query(query)
        if not query:
            return []  # Do not pay for an empty question
        return self._store.search(self._embedder.embed_query(query), k)
