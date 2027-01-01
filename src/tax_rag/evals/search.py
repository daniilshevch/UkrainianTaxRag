"""Usage: python -m tax_rag.evals.search data/chunks/unlp-dev_tree-2000-200.jsonl [--pay]

Measures BM25, vector and hybrid search on the questions of UNLP 2026. The search works in
memory: it gives the same results as PostgreSQL and needs no database.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import truststore
from langchain.embeddings import init_embeddings

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.costs import open_ledger
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.embeddings.tokens import token_counter
from tax_rag.evals.metrics import difference_interval, first_right, mrr_at, recall_at
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.runs import MRR_DEPTH, RECALL_AT, append_runs, current_commit, format_table
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import HYBRID_WEIGHTS, RRF_K, fuse
from tax_rag.retrieval.results import SearchResult
from tax_rag.store.memory import MemoryStore

DEPTH = 50  # Results of each search that are looked at, and candidates for the fusion
# The fusion of the first experiments, to see what the chosen settings give.
EQUAL = {"rrf_k": 60, "weights": (0.5, 0.5)}
CHOSEN = {"rrf_k": RRF_K, "weights": HYBRID_WEIGHTS}
COMPARISONS = (
    ("hybrid equal", "hybrid"),
    ("bm25", "hybrid"),
    ("dense", "hybrid"),
)


def measure(questions: Sequence[UnlpQuestion], results: Sequence[Sequence[SearchResult]]) -> dict:
    """Return the metrics and, for comparisons, the place of the right page per question."""
    pairs = list(zip(questions, results, strict=True))
    pages = [first_right(found, question.is_on_page) for question, found in pairs]
    documents = [first_right(found, question.is_in_document) for question, found in pairs]
    metrics = {f"recall@{k}": recall_at(pages, k) for k in RECALL_AT}
    metrics[f"mrr@{MRR_DEPTH}"] = mrr_at(pages, MRR_DEPTH)
    metrics |= {f"document recall@{k}": recall_at(documents, k) for k in RECALL_AT}
    for domain in sorted({question.domain for question in questions}):
        own = [p for q, p in zip(questions, pages, strict=True) if q.domain == domain]
        metrics[f"{domain} recall@5"] = recall_at(own, 5)
    return {"metrics": {name: round(value, 4) for name, value in metrics.items()}, "places": pages}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.search")
    parser.add_argument("chunks", type=Path, help="JSON Lines file with chunks of UNLP files")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--pay", action="store_true", help="make missing question vectors")
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("results/search.jsonl"))
    args = parser.parse_args(argv)

    truststore.inject_into_ssl()  # Trust the certificates of the operating system
    settings = load_settings()
    model = settings.require("embeddings")
    folder = model_folder(args.embeddings_dir, model)

    all_questions = read_questions(args.questions)
    split = split_documents(all_questions)
    questions = [q for q in all_questions if split[q.doc_id] == args.split]
    queries = {
        "question": [q.text for q in questions],
        "question + options": [q.text_with_options for q in questions],
    }

    saved = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    tokens, cost = 0, 0.0
    if missing := saved.missing([text for texts in queries.values() for text in texts]):
        tokens = sum(map(token_counter(model), missing))
        cost = tokens * float(settings.require("embeddings_price")) / 1e6
        print(f"Questions without a vector: {len(missing)}, {tokens:,} tokens, ${cost:.4f}")
        if not args.pay:
            print("Nothing was sent. Add --pay to make the vectors.")
            return
        with open_ledger().request("vectors of questions", model, cost) as payment:
            saved.add(missing, init_embeddings(model))
            payment.cost, payment.details = cost, {"input_tokens": tokens}

    chunks = read_records(Chunk, args.chunks)
    vectors = load_vectors(folder / f"{args.chunks.stem}.parquet", chunks, model)
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(saved, MemoryStore(chunks, vectors))
    both = {**bm25.config, "embeddings": model}
    settings_of = {
        "bm25": bm25.config,
        "dense": {"embeddings": model},
        "hybrid equal": {**both, **EQUAL},
        "hybrid": {**both, **CHOSEN},
    }
    common = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "dataset": f"unlp-2026-{args.split}",
        "questions": len(questions),
    }
    print(f"{len(questions)} questions ({args.split}), {args.chunks.stem}")
    runs = []
    for query, texts in queries.items():
        results = {
            "bm25": [bm25.search(text, DEPTH) for text in texts],
            "dense": [dense.search(text, DEPTH) for text in texts],
        }
        pairs = list(zip(results["bm25"], results["dense"], strict=True))
        results["hybrid equal"] = [fuse(pair, DEPTH, **EQUAL) for pair in pairs]
        results["hybrid"] = [fuse(pair, DEPTH, **CHOSEN) for pair in pairs]
        measured = {method: measure(questions, found) for method, found in results.items()}
        new_runs = [
            {
                **common,
                "config": {
                    "method": method,
                    "query": query,
                    "chunks": args.chunks.stem,
                    "depth": DEPTH,
                    **settings_of[method],
                },
                "metrics": values["metrics"],
            }
            for method, values in measured.items()
        ]
        runs += new_runs
        print(f"\nQuery: {query}\n\n{format_table(new_runs)}")
        _print_changes(questions, {m: v["places"] for m, v in measured.items()})

    # The vectors of all questions are shared by the methods and paid for once.
    runs[0] |= {"tokens": tokens, "cost_usd": round(cost, 6)}
    append_runs(args.output, runs)
    print(f"\nTokens: {tokens:,}, price: ${cost:.4f}. Saved to {args.output}")


def _print_changes(
    questions: Sequence[UnlpQuestion], places: dict[str, list[int | None]], k: int = 5
) -> None:
    print(f"\nChange of recall@{k}, with a 95% interval over documents:")
    groups = [q.doc_id for q in questions]
    hits = {method: [p is not None and p <= k for p in own] for method, own in places.items()}
    for before, after in COMPARISONS:
        change = (sum(hits[after]) - sum(hits[before])) / len(questions)
        low, high = difference_interval(hits[before], hits[after], groups)
        print(f"  {before} -> {after}: {change:+.3f} ({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
