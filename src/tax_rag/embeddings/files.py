"""Vectors in Parquet files: a table with one row per chunk.

Parquet is binary and stores columns separately, so millions of numbers are read quickly.
The files are also how vectors travel from a GPU notebook to this computer.
"""

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tax_rag.chunking.chunks import Chunk


class VectorFileError(RuntimeError):
    """The file does not match the model or the chunks."""


def text_hash(chunk: Chunk) -> str:
    """Identify the exact text that the model received."""
    return hash_text(chunk.search_text)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def model_folder(root: Path, model: str) -> Path:
    """Each model has its own folder: vectors of different models cannot be compared."""
    return root / re.sub(r"[^\w.-]+", "_", model)


def write_vectors(
    path: Path, chunks: Sequence[Chunk], vectors: Mapping[str, np.ndarray], model: str
) -> None:
    """Save the vectors of the chunks that have one. `vectors` is keyed by text hash."""
    rows = [(c.chunk_id, h) for c in chunks if (h := text_hash(c)) in vectors]
    if not rows:
        return
    ids, hashes = zip(*rows, strict=True)
    write_table(path, ids, hashes, np.stack([vectors[h] for h in hashes]), model)


def write_table(
    path: Path, ids: Sequence[str], hashes: Sequence[str], matrix: np.ndarray, model: str
) -> None:
    matrix = matrix.astype(np.float32)
    table = pa.table(
        {
            "chunk_id": list(ids),
            "text_hash": list(hashes),
            "vector": pa.FixedSizeListArray.from_arrays(matrix.ravel(), matrix.shape[1]),
        }
    ).replace_schema_metadata({"model": model})
    path.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted write must not damage vectors that are already paid for.
    temporary = path.with_suffix(".tmp")
    pq.write_table(table, temporary)
    os.replace(temporary, path)


def read_known_vectors(folder: Path, model: str) -> dict[str, np.ndarray]:
    """Collect all vectors of a model by text hash.

    Two revisions of a law share most of their texts, and those need no new vectors.
    """
    known: dict[str, np.ndarray] = {}
    for path in sorted(folder.glob("*.parquet")):
        _, hashes, matrix = read_table(path, model)
        known.update(zip(hashes, matrix, strict=True))
    return known


def load_vectors(path: Path, chunks: Sequence[Chunk], model: str) -> np.ndarray:
    """Return a table for `MemoryStore`: row `i` belongs to `chunks[i]`."""
    ids, hashes, matrix = read_table(path, model)
    row_of = {key: row for row, key in enumerate(zip(ids, hashes, strict=True))}
    try:
        return matrix[[row_of[c.chunk_id, text_hash(c)] for c in chunks]]
    except KeyError as error:
        chunk_id = error.args[0][0]
        raise VectorFileError(
            f"{path} has no vector for the current text of {chunk_id}. Run the embeddings command."
        ) from None


def read_table(path: Path, model: str) -> tuple[list[str], list[str], np.ndarray]:
    table = pq.read_table(path)
    saved_model = (table.schema.metadata or {}).get(b"model", b"").decode()
    if saved_model != model:
        raise VectorFileError(f"{path} was made by {saved_model!r}, not by {model!r}")
    column = table["vector"].combine_chunks()
    matrix = column.flatten().to_numpy().reshape(len(column), -1)
    return table["chunk_id"].to_pylist(), table["text_hash"].to_pylist(), matrix
