"""Usage: python -m tax_rag.retrieval "Хто звільняється від сплати єдиного внеску?"

Shows where BM25, vector search and their hybrid put each chunk. The database must be
loaded with `python -m tax_rag.store`. One question costs a tiny fraction of a cent.
"""

import argparse
import sys

import psycopg
import truststore
from langchain.embeddings import init_embeddings

from tax_rag.config import load_settings
from tax_rag.embeddings.tokens import token_counter
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.comparison import compare, format_rows
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.tokens import clean_query
from tax_rag.store.postgres import PostgresStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tax_rag.retrieval",
        description="Compare BM25, vector and hybrid search on one question.",
    )
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="results of each search to show")
    parser.add_argument("--candidates", type=int, default=50, help="results given to the fusion")
    parser.add_argument("--collections", nargs="+", help="instead of RAG_COLLECTIONS")
    args = parser.parse_args(argv)
    if not 1 <= args.k <= args.candidates:
        parser.error("-k must be between 1 and --candidates")
    question = clean_query(args.question)
    if not question:
        parser.error("the question is empty")

    truststore.inject_into_ssl()  # Trust the certificates of the operating system
    settings = load_settings()
    model = settings.require("embeddings")
    price = float(settings.require("embeddings_price"))
    collections = args.collections or settings.require("collections").split(",")

    with psycopg.connect(settings.require("database_url")) as connection:
        store = PostgresStore(connection, collections, model)
        bm25 = BM25Retriever(store.chunks()).search(question, args.candidates)
        dense = DenseRetriever(init_embeddings(model), store).search(question, args.candidates)

    print(f"{question}\n")
    print(format_rows(compare(bm25, dense, args.k), args.k))
    tokens = token_counter(model)(question)
    print(f"\n'-' means: not in the top {args.candidates} of this search")
    print(f"Tokens: {tokens}, price: ${tokens * price / 1e6:.7f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
