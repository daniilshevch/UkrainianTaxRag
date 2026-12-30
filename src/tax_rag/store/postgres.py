"""Chunks and vectors in PostgreSQL with the pgvector extension.

    chunks               one row per chunk, shared by all models
    vectors_<model>      one row per chunk, a separate table for each model

Models have vectors of different sizes, and a new model must not touch the vectors of
the others. A collection is one file of chunks: one document revision, cut in one way.
"""

import re
from collections.abc import Sequence

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import Connection, sql

from tax_rag.chunking.chunks import Chunk
from tax_rag.retrieval.results import SearchResult

_MAX_NAME = 63  # PostgreSQL silently cuts longer names, and two models could share a table


def vector_table(model: str) -> str:
    name = "vectors_" + re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
    if len(name) > _MAX_NAME:
        raise ValueError(f"the table name {name!r} is longer than {_MAX_NAME} characters")
    return name


def save_collection(
    connection: Connection,
    collection: str,
    chunks: Sequence[Chunk],
    vectors: np.ndarray,
    model: str,
) -> None:
    """Replace the vectors of one model. Row `i` of `vectors` belongs to `chunks[i]`.

    Everything happens in one transaction: a failure leaves the old data in place. If the
    chunks have changed, the vectors of all models for them are deleted as outdated.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    table = sql.Identifier(vector_table(model))
    register_vector(connection)  # Cursors know only the types registered before them
    with connection.transaction(), connection.cursor() as cursor:
        _create_tables(cursor, table, vectors.shape[1])
        ids = _save_chunks(cursor, collection, chunks)
        cursor.execute(sql.SQL("DELETE FROM {} WHERE chunk = ANY(%s)").format(table), [ids])
        copy_rows = sql.SQL("COPY {} (chunk, vector) FROM STDIN WITH (FORMAT BINARY)")
        with cursor.copy(copy_rows.format(table)) as copy:
            copy.set_types(["int8", "vector"])
            for chunk_id, vector in zip(ids, vectors, strict=True):
                copy.write_row((chunk_id, vector))


def _create_tables(cursor, table: sql.Identifier, size: int) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            collection text NOT NULL,
            position int NOT NULL,       -- Order in the document
            data jsonb NOT NULL,         -- The whole chunk with its metadata
            UNIQUE (collection, position)
        )
        """
    )
    cursor.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS {} (
                chunk bigint PRIMARY KEY REFERENCES chunks ON DELETE CASCADE,
                vector vector({}) NOT NULL
            )
            """
        ).format(table, sql.Literal(size))
    )


def _save_chunks(cursor, collection: str, chunks: Sequence[Chunk]) -> list[int]:
    """Return the ids of the chunks in the given order."""
    select = "SELECT id, data::text FROM chunks WHERE collection = %s ORDER BY position"
    saved = cursor.execute(select, [collection]).fetchall()
    if [Chunk.model_validate_json(data) for _, data in saved] != list(chunks):
        cursor.execute("DELETE FROM chunks WHERE collection = %s", [collection])
        with cursor.copy("COPY chunks (collection, position, data) FROM STDIN") as copy:
            for position, chunk in enumerate(chunks):
                copy.write_row((collection, position, chunk.model_dump_json(exclude_defaults=True)))
        saved = cursor.execute(select, [collection]).fetchall()
    return [chunk_id for chunk_id, _ in saved]


class PostgresStore:
    """Has the same interface and gives the same results as `MemoryStore`.

    Without an index PostgreSQL compares the question with every vector of the collections.
    """

    def __init__(self, connection: Connection, collections: Sequence[str], model: str) -> None:
        self._connection = connection
        self._collections = list(collections)
        register_vector(connection)
        # The inner query compares vectors, the outer one reads the texts of the best only:
        # in one query PostgreSQL would prepare the text of every chunk before sorting.
        # Equal distances keep the document order, as in `MemoryStore`.
        self._query = sql.SQL(
            """
            SELECT c.data::text, 1 - best.distance
            FROM (
                SELECT v.chunk, v.vector <=> %(vector)s AS distance,
                       array_position(%(collections)s, c.collection) AS collection, c.position
                FROM {} AS v JOIN chunks AS c ON c.id = v.chunk
                WHERE c.collection = ANY(%(collections)s)
                ORDER BY distance, collection, position
                LIMIT %(k)s
            ) AS best JOIN chunks AS c ON c.id = best.chunk
            ORDER BY best.distance, best.collection, best.position
            """
        ).format(sql.Identifier(vector_table(model)))
        self._check_collections(sql.Identifier(vector_table(model)))

    def _check_collections(self, table: sql.Identifier) -> None:
        """A misspelled or half-loaded collection must not look like "nothing found"."""
        query = sql.SQL(
            """
            SELECT c.collection FROM chunks AS c LEFT JOIN {} AS v ON v.chunk = c.id
            GROUP BY c.collection HAVING count(*) = count(v.chunk)
            """
        )
        ready = {name for (name,) in self._connection.execute(query.format(table))}
        if missing := [name for name in self._collections if name not in ready]:
            raise ValueError(f"not loaded for this model: {', '.join(missing)}")

    def chunks(self) -> list[Chunk]:
        """Return all chunks of the collections, so that BM25 can index the same ones."""
        rows = self._connection.execute(
            """
            SELECT data::text FROM chunks WHERE collection = ANY(%(collections)s)
            ORDER BY array_position(%(collections)s, collection), position
            """,
            {"collections": self._collections},
        )
        return [Chunk.model_validate_json(data) for (data,) in rows]

    def search(self, vector: Sequence[float], k: int) -> list[SearchResult]:
        if k < 1:
            raise ValueError("k must be positive")
        query = np.asarray(vector, dtype=np.float32)
        # pgvector returns NaN for a zero vector, and the order would be meaningless.
        if not (np.isfinite(query).all() and query.any()):
            raise ValueError("the vector is zero or contains NaN or infinity")
        rows = self._connection.execute(self._query, self._parameters(query, k))
        return [
            SearchResult(chunk=Chunk.model_validate_json(data), rank=rank, score=score)
            for rank, (data, score) in enumerate(rows, start=1)
        ]

    def explain(self, vector: Sequence[float], k: int) -> str:
        """Return the plan of the search: it shows whether an index is used."""
        query = sql.SQL("EXPLAIN ") + self._query
        rows = self._connection.execute(
            query, self._parameters(np.asarray(vector, dtype=np.float32), k)
        )
        return "\n".join(line for (line,) in rows)

    def _parameters(self, vector: np.ndarray, k: int) -> dict:
        return {"vector": vector, "collections": self._collections, "k": k}
