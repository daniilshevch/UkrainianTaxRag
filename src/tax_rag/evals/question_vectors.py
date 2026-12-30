"""Vectors of evaluation questions, paid for once, so that repeated runs are free."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tax_rag.embeddings.files import hash_text, read_table, write_table
from tax_rag.retrieval.dense import QueryEmbedder
from tax_rag.retrieval.tokens import clean_query


class SavedQuestions:
    """Gives saved vectors to `DenseRetriever` in place of the model."""

    def __init__(self, path: Path, model: str) -> None:
        self._path = path
        self._model = model
        self._vectors: dict[str, np.ndarray] = {}
        if path.exists():
            _, hashes, matrix = read_table(path, model)
            self._vectors = dict(zip(hashes, matrix, strict=True))

    def missing(self, questions: Iterable[str]) -> list[str]:
        """Return the cleaned texts that have no vector, each once."""
        texts = dict.fromkeys(clean_query(question) for question in questions)
        return [text for text in texts if hash_text(text) not in self._vectors]

    def add(self, texts: list[str], embedder: QueryEmbedder) -> None:
        """Ask the model for each text and save the answers.

        `embed_query` takes one text at a time, but some models treat questions and
        documents differently, so `embed_documents` would be wrong here.
        """
        with ThreadPoolExecutor(max_workers=8) as pool:
            vectors = list(pool.map(embedder.embed_query, texts))
        for text, vector in zip(texts, vectors, strict=True):
            self._vectors[hash_text(text)] = np.asarray(vector, dtype=np.float32)
        hashes = list(self._vectors)
        write_table(self._path, hashes, hashes, np.stack(list(self._vectors.values())), self._model)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vectors[hash_text(text)]
