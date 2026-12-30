"""Finds which texts still need a vector and sends them to the model in batches."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple, Protocol

import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings.files import text_hash


class DocumentEmbedder(Protocol):
    """The part of a LangChain `Embeddings` model that is needed here."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class Text(NamedTuple):
    hash: str
    text: str
    tokens: int


def missing_texts(
    chunks: Iterable[Chunk], known: Mapping[str, np.ndarray], count_tokens: Callable[[str], int]
) -> list[Text]:
    """Return each text without a vector once, with its size."""
    missing = {h: c.search_text for c in chunks if (h := text_hash(c)) not in known}
    return [Text(h, text, count_tokens(text)) for h, text in missing.items()]


def make_batches(texts: Iterable[Text], max_tokens: int) -> Iterator[list[Text]]:
    """Group neighbouring texts, so that a batch does not exceed `max_tokens`."""
    batch: list[Text] = []
    size = 0
    for text in texts:
        if batch and size + text.tokens > max_tokens:
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += text.tokens
    if batch:
        yield batch


def embed_batch(embedder: DocumentEmbedder, batch: Sequence[Text]) -> dict[str, np.ndarray]:
    vectors = np.asarray(embedder.embed_documents([t.text for t in batch]), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(batch):
        raise RuntimeError(f"{len(batch)} texts were sent, but the answer is {vectors.shape}")
    return {t.hash: vector for t, vector in zip(batch, vectors, strict=True)}
