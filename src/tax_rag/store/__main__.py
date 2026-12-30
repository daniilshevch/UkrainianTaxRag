"""Usage: python -m tax_rag.store data/chunks/*.jsonl

Loads chunks and their saved vectors into PostgreSQL. Nothing is paid for.
"""

import argparse
import sys
from pathlib import Path

import psycopg

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.parsing.blocks import read_records
from tax_rag.store.postgres import save_collection


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.store", description="Load chunks and vectors into PostgreSQL."
    )
    parser.add_argument("sources", type=Path, nargs="+", help="JSON Lines files with chunks")
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    args = parser.parse_args(argv)

    settings = load_settings()
    model = settings.require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    with psycopg.connect(settings.require("database_url")) as connection:
        for source in args.sources:
            chunks = read_records(Chunk, source)
            vectors = load_vectors(folder / f"{source.stem}.parquet", chunks, model)
            save_collection(connection, source.stem, chunks, vectors, model)
            connection.commit()
            print(f"{source.stem}: {len(chunks)} chunks")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
