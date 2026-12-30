"""Keyword search with BM25.

The score of a chunk is a sum over the words of the question:

    idf(word) * tf / (tf + k1 * (1 - b + b * length / average_length))

`tf` is how many times the word occurs in the chunk, and `idf` is large for rare words.
`k1` sets how fast repeated words stop adding to the score, `b` how much long chunks lose.
"""

from collections.abc import Sequence
from typing import Literal

import bm25s
import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.lemmas import lemmatize
from tax_rag.retrieval.results import SearchResult, make_results
from tax_rag.retrieval.tokens import tokenize


class BM25Retriever:
    """An index over the given chunks, kept in memory and built in seconds.

    Word statistics depend on all chunks, so different collections need separate indexes.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        words: Literal["lemmas", "forms"] = "lemmas",
    ) -> None:
        """`words="forms"` compares words as they are written, for experiments."""
        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        self._chunks = list(chunks)
        self.config = {"k1": k1, "b": b, "words": words}  # Saved with evaluation results
        self._split = lemmatize if words == "lemmas" else tokenize
        self._index = bm25s.BM25(method="lucene", k1=k1, b=b)
        self._index.index([self._split(c.search_text) for c in self._chunks], show_progress=False)

    def search(self, query: str, k: int) -> list[SearchResult]:
        """Return the best chunks. Chunks without any word of the question are left out."""
        if k < 1:
            raise ValueError("k must be positive")
        known = [token for token in self._split(query) if token in self._index.vocab_dict]
        if not known:
            return []
        scores = self._index.get_scores(known)
        # A stable sort keeps the document order for equal scores, so runs are repeatable.
        order = np.argsort(-scores, kind="stable")[:k]
        return make_results(self._chunks, scores, order[scores[order] > 0])
