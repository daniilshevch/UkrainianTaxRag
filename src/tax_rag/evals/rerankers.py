"""Usage: python -m tax_rag.evals.rerankers <chunks> --rerankers <name> <name>

Compares the hybrid search alone with the same search followed by each reranker, on UNLP.
The scores must be saved before (`tax_rag.evals.rerank_scores`), so no model runs here.
The names are written as in RAG_RERANKER. The model is chosen on dev; `--split test` only
checks the choice.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.evals.chunk_sizes import MAIN_BUDGET, has_answer
from tax_rag.evals.final import Measured, measure
from tax_rag.evals.metrics import difference_interval, mrr_at, recall_at
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.rerank_scores import scores_path
from tax_rag.evals.runs import append_runs, current_commit
from tax_rag.evals.unlp import read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.rerank.base import RERANK_CANDIDATES, PairScorer, rerank
from tax_rag.rerank.saved import SavedScores
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import CANDIDATES, HybridRetriever
from tax_rag.retrieval.results import SearchResult
from tax_rag.store.memory import MemoryStore

BASE = "none"


def rerank_first(
    query: str, results: Sequence[SearchResult], scorer: PairScorer, count: int
) -> list[SearchResult]:
    """Order the first `count` results by the model. The others follow in the old order."""
    return rerank(query, results[:count], scorer) + list(results[count:])


def per_question(measured: Measured) -> dict[str, np.ndarray]:
    """Return the values that are averaged into the metrics, to compare two variants."""
    return {
        "recall@1": np.array([place == 1 for place in measured.places]),
        "mrr@10": np.array([1 / p if p is not None and p <= 10 else 0 for p in measured.places]),
        f"page recall@{MAIN_BUDGET} chars": measured.page,
        f"answer recall@{MAIN_BUDGET} chars": measured.answer,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.rerankers")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("--rerankers", nargs="+", required=True)
    parser.add_argument("--candidates", type=int, nargs="+", default=[RERANK_CANDIDATES])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--scores-dir", type=Path, default=Path("data/rerank"))
    parser.add_argument("--output", type=Path, default=Path("results/rerankers.jsonl"))
    args = parser.parse_args(argv)

    model = load_settings().require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    chunks = read_records(Chunk, args.chunks)
    vectors = load_vectors(folder / f"{args.chunks.stem}.parquet", chunks, model)
    saved = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    search = HybridRetriever(
        BM25Retriever(chunks), DenseRetriever(saved, MemoryStore(chunks, vectors))
    )
    scorers = {
        name: SavedScores(scores_path(args.scores_dir, name, args.chunks))
        for name in args.rerankers
    }
    questions = read_questions(args.questions)
    split = split_documents(questions)
    questions = [q for q in questions if split[q.doc_id] == args.split]
    checkable = [any(has_answer(q, chunk) for chunk in chunks) for q in questions]
    documents = [q.doc_id for q in questions]
    groups = {"answer": [d for d, ok in zip(documents, checkable, strict=True) if ok]}

    common = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "dataset": f"unlp-2026-{args.split}",
        "questions": len(questions),
        "questions_with_answer": sum(checkable),
    }
    print(f"{args.split}: {len(questions)} questions, {sum(checkable)} with a checkable answer")
    variants = [(BASE, None)] + [(name, n) for n in args.candidates for name in scorers]
    runs = []
    for query, texts in {
        "question": [q.text for q in questions],
        "question + options": [q.text_with_options for q in questions],
    }.items():
        found = [search.search(text, CANDIDATES) for text in texts]
        values, table = {}, []
        for name, count in variants:
            results = found
            if count is not None:
                results = [
                    rerank_first(text, r, scorers[name], count)
                    for text, r in zip(texts, found, strict=True)
                ]
            measured = measure(questions, results, checkable)
            values[name, count] = per_question(measured)
            metrics = {f"recall@{k}": recall_at(measured.places, k) for k in (1, 3, 5, 10)}
            metrics["mrr@10"] = mrr_at(measured.places, 10)
            for kind, right in (("page", measured.page), ("answer", measured.answer)):
                metrics[f"{kind} recall@{MAIN_BUDGET} chars"] = right.mean()
            for domain in sorted({q.domain for q in questions}):
                own = np.array([q.domain == domain for q in questions])
                metrics[f"{domain} page recall@{MAIN_BUDGET} chars"] = measured.page[own].mean()
            metrics = {key: round(float(value), 4) for key, value in metrics.items()}
            config = {"reranker": name, "candidates": count, "query": query}
            config |= {"chunks": args.chunks.stem, "embeddings": model}
            table.append({**common, "config": config, "metrics": metrics})
        changes = _changes(values, documents, groups["answer"])
        table[0]["changes"] = changes
        runs += table
        _print(query, table, changes)
    append_runs(args.output, runs)
    print(f"\nSaved to {args.output}")


def _changes(values: dict, documents: list[str], with_answer: list[str]) -> list[dict]:
    """Compare, question by question, each two variants that differ in one thing."""
    changes = []
    for before, after in combinations(values, 2):
        if before[0] != BASE and before[0] != after[0] and before[1] != after[1]:
            continue  # Another model and another number of candidates at once
        for metric, first in values[before].items():
            second = values[after][metric]
            groups = with_answer if metric.startswith("answer") else documents
            low, high = difference_interval(first, second, groups)
            change = float(np.mean(second, dtype=float) - np.mean(first, dtype=float))
            numbers = {"change": change, "low": low, "high": high}
            numbers = {key: round(value, 4) for key, value in numbers.items()}
            changes.append({"before": before, "after": after, "metric": metric, **numbers})
    return changes


def _print(query: str, runs: Sequence[dict], changes: Sequence[dict]) -> None:
    names = list(runs[0]["metrics"])
    print(f"\nQuery: {query}\n\n| Reranker | Candidates | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 2) + "|")
    for run in runs:
        config = run["config"]
        numbers = " | ".join(f"{run['metrics'][name]:.3f}" for name in names)
        print(f"| {_short(config['reranker'])} | {config['candidates'] or '-'} | {numbers} |")
    print("\nChanges with a 95% interval over documents:")
    for c in changes:
        (first, n), (second, m) = c["before"], c["after"]
        print(
            f"  {_short(first)} {n or ''} -> {_short(second)} {m}, {c['metric']}: "
            f"{c['change']:+.3f} ({c['low']:+.3f} to {c['high']:+.3f})"
        )


def _short(name: str) -> str:
    return name.partition("@")[0].rpartition("/")[2]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
