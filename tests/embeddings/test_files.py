import numpy as np
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.embeddings.files import (
    VectorFileError,
    load_vectors,
    model_folder,
    read_known_vectors,
    text_hash,
    write_vectors,
)


def chunk(name: str, text: str) -> Chunk:
    return Chunk(chunk_id=name, doc_id="doc", block_ids=("b",), context="", text=text, path=())


A, B = chunk("a", "перший"), chunk("b", "другий")
VECTORS = {text_hash(A): np.array([1, 2, 3]), text_hash(B): np.array([4, 5, 6])}


def test_vectors_follow_the_order_of_the_chunks(tmp_path):
    path = tmp_path / "x.parquet"
    write_vectors(path, [A, B], VECTORS, "p:m")
    assert load_vectors(path, [B, A], "p:m").tolist() == [[4, 5, 6], [1, 2, 3]]
    assert list(tmp_path.iterdir()) == [path]  # No temporary file is left


def test_file_of_another_model_is_rejected(tmp_path):
    path = tmp_path / "x.parquet"
    write_vectors(path, [A], VECTORS, "p:m")
    with pytest.raises(VectorFileError, match="made by 'p:m', not by 'p:other'"):
        load_vectors(path, [A], "p:other")


def test_changed_text_needs_a_new_vector(tmp_path):
    path = tmp_path / "x.parquet"
    write_vectors(path, [A], VECTORS, "p:m")
    with pytest.raises(VectorFileError, match="current text of a"):
        load_vectors(path, [chunk("a", "змінений")], "p:m")


def test_chunks_without_a_vector_are_not_written(tmp_path):
    write_vectors(tmp_path / "x.parquet", [A, chunk("c", "новий")], VECTORS, "p:m")
    assert list(read_known_vectors(tmp_path, "p:m")) == [text_hash(A)]


def test_each_model_has_its_own_folder(tmp_path):
    assert model_folder(tmp_path, "openai:small").name == "openai_small"
    assert model_folder(tmp_path, "huggingface:BAAI/bge-m3").name == "huggingface_BAAI_bge-m3"
