"""Usage: python -m tax_rag.store.hnsw_experiment data/chunks/27*.jsonl data/chunks/24*.jsonl

Compares three searches over the same loaded collections: exact in memory, exact in
PostgreSQL, and with an HNSW index. The index is built in a transaction that is rolled
back, so the database stays without it.

    recall@10 = how many of the 10 nearest chunks the search found, on average

Vectors of random chunks are used as questions, which costs nothing. Real questions look
less like the chunks, so their recall may differ.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.parsing.blocks import read_records
from tax_rag.store.base import VectorStore
from tax_rag.store.memory import MemoryStore
from tax_rag.store.postgres import PostgresStore, vector_table

K = 10


def run(store: VectorStore, questions: np.ndarray) -> tuple[list[list[str]], np.ndarray]:
    """Return the found chunk ids and the time of each search in milliseconds."""
    store.search(questions[0], K)  # The first search is slower: caches are empty
    found, times = [], []
    for question in questions:
        start = time.perf_counter()
        # The nearest chunk is the question itself, so it is not counted.
        found.append([r.chunk.chunk_id for r in store.search(question, K + 1)][1:])
        times.append((time.perf_counter() - start) * 1000)
    return found, np.array(times)


def recall(found: Sequence[Sequence[str]], exact: Sequence[Sequence[str]]) -> float:
    return float(np.mean([len(set(f) & set(e)) / K for f, e in zip(found, exact, strict=True)]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.store.hnsw_experiment")
    parser.add_argument("sources", type=Path, nargs="+", help="loaded files with chunks")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    args = parser.parse_args(argv)

    settings = load_settings()
    model = settings.require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    files = {source.stem: read_records(Chunk, source) for source in args.sources}
    chunks = [chunk for file in files.values() for chunk in file]
    vectors = np.vstack([load_vectors(folder / f"{n}.parquet", c, model) for n, c in files.items()])
    picked = np.random.default_rng(0).choice(len(chunks), args.questions, replace=False)
    questions = vectors[picked]

    exact, times = run(MemoryStore(chunks, vectors), questions)

    def report(name: str, found: list[list[str]], times: np.ndarray) -> None:
        median, slow = np.percentile(times, [50, 95])
        print(f"{name:32}  {recall(found, exact):9.4f}  {median:6.1f} ms  {slow:6.1f} ms")

    print(f"{len(chunks)} chunks, {len(questions)} questions\n")
    print(f"{'search':32}  recall@{K}     median        p95")
    report("memory, exact", exact, times)
    with psycopg.connect(settings.require("database_url")) as connection:
        # A plan prepared before the index was built could be used again without the index.
        connection.prepare_threshold = None
        store = PostgresStore(connection, list(files), model)
        report("pgvector, exact", *run(store, questions))

        table = sql.Identifier(vector_table(model))
        start = time.perf_counter()
        connection.execute(
            sql.SQL("CREATE INDEX ON {} USING hnsw (vector vector_cosine_ops)").format(table)
        )
        seconds = time.perf_counter() - start
        # Rows of other collections are dropped after the index is read, so a plain scan may
        # return too few. The iterative scan continues until there are enough.
        connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        for size in (40, 100, 200):
            connection.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(size)))
            if "_vector_idx" not in store.explain(questions[0], K):
                raise RuntimeError("PostgreSQL does not use the index, the numbers mean nothing")
            report(f"pgvector, HNSW, ef_search={size}", *run(store, questions))
        print(f"\nThe index was built in {seconds:.1f} s")
        connection.rollback()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
