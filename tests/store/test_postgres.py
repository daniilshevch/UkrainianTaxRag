"""These tests need the database from docker-compose.yml and are skipped without it.

Every test works in its own schema inside a transaction that is rolled back, so the
loaded data is never touched.
"""

import numpy as np
import psycopg
import pytest

from tax_rag.chunking.chunks import Chunk
from tax_rag.store.memory import MemoryStore
from tax_rag.store.postgres import PostgresStore, save_collection, vector_table

URL = "postgresql://tax_rag:tax_rag@127.0.0.1:5432/tax_rag"


@pytest.fixture
def connection():
    try:
        connection = psycopg.connect(URL, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("the database is not running: docker compose up -d")
    with connection:
        connection.execute("CREATE SCHEMA test_store")
        connection.execute("SET LOCAL search_path TO test_store, public")
        yield connection
        connection.rollback()


def chunks(count: int, text: str = "текст › «є»") -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"c{n}", doc_id="doc", block_ids=("b",), context="", text=text, path=("ПКУ",)
        )
        for n in range(count)
    ]


def ids(results) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_results_are_the_same_as_in_memory(connection):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(200, 8)).astype(np.float32)
    vectors[50:60] = vectors[50]  # Equal distances
    data = chunks(200)
    save_collection(connection, "law", data, vectors, "p:m")
    store, memory = PostgresStore(connection, ["law"], "p:m"), MemoryStore(data, vectors)
    for query in [vectors[50], *rng.normal(size=(20, 8))]:
        found, expected = store.search(query, 15), memory.search(query, 15)
        assert [(r.rank, r.chunk) for r in found] == [(r.rank, r.chunk) for r in expected]
        assert [r.score for r in found] == pytest.approx([r.score for r in expected], abs=1e-5)


def test_only_the_chosen_collections_are_searched(connection):
    save_collection(connection, "a", chunks(2), np.eye(2), "p:m")
    save_collection(connection, "b", chunks(1), np.array([[1, 0]]), "p:m")
    assert ids(PostgresStore(connection, ["a"], "p:m").search([1, 0], 9)) == ["c0", "c1"]
    # Equal distances: the first collection of the list wins.
    assert ids(PostgresStore(connection, ["b", "a"], "p:m").search([0, 1], 9)) == ["c1", "c0", "c0"]


def test_chunks_are_returned_in_the_order_of_the_collections(connection):
    save_collection(connection, "a", chunks(2, "перша"), np.eye(2), "p:m")
    save_collection(connection, "b", chunks(1, "друга"), np.eye(2)[:1], "p:m")
    assert PostgresStore(connection, ["b", "a"], "p:m").chunks() == [
        *chunks(1, "друга"),
        *chunks(2, "перша"),
    ]


def test_a_new_model_keeps_the_vectors_of_the_old_one(connection):
    save_collection(connection, "law", chunks(2), np.eye(2), "p:small")
    save_collection(connection, "law", chunks(2), np.eye(3)[:2], "p:large")
    assert ids(PostgresStore(connection, ["law"], "p:small").search([0, 1], 1)) == ["c1"]
    assert ids(PostgresStore(connection, ["law"], "p:large").search([0, 1, 0], 1)) == ["c1"]


def test_changed_chunks_make_old_vectors_unusable(connection):
    save_collection(connection, "law", chunks(2), np.eye(2), "p:small")
    save_collection(connection, "law", chunks(2), np.eye(3)[:2], "p:large")
    save_collection(connection, "law", chunks(2, "нова редакція"), np.eye(2), "p:small")
    [result] = PostgresStore(connection, ["law"], "p:small").search([1, 0], 1)
    assert result.chunk.text == "нова редакція"
    with pytest.raises(ValueError, match="not loaded for this model: law"):
        PostgresStore(connection, ["law"], "p:large")


def test_failed_load_leaves_the_old_data(connection):
    save_collection(connection, "law", chunks(2), np.eye(2), "p:m")
    with pytest.raises(psycopg.Error):  # Another vector size for the same model
        save_collection(connection, "law", chunks(3), np.eye(3), "p:m")
    assert len(PostgresStore(connection, ["law"], "p:m").search([1, 0], 9)) == 2


def test_wrong_questions_are_rejected(connection):
    save_collection(connection, "law", chunks(2), np.eye(2), "p:m")
    store = PostgresStore(connection, ["law"], "p:m")
    with pytest.raises(ValueError, match="zero or contains"):
        store.search([0, 0], 1)
    with pytest.raises(ValueError, match="positive"):
        store.search([1, 0], 0)
    with pytest.raises(ValueError, match="not loaded.*typo"):
        PostgresStore(connection, ["law", "typo"], "p:m")


def test_table_name_is_safe():
    assert vector_table("openai:text-embedding-3-small") == "vectors_openai_text_embedding_3_small"
    assert vector_table('x"; DROP TABLE chunks') == "vectors_x_drop_table_chunks"
    with pytest.raises(ValueError, match="longer than 63"):
        vector_table("p:" + "m" * 80)
