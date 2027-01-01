"""Usage: python -m tax_rag.evals.final --split test [--pay]

Repeats the chosen changes of the search one after another and shows what each of them
gave. The settings were chosen on dev; test only checks them, so nothing may be changed
after looking at it.
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import truststore
from langchain.embeddings import init_embeddings

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.costs import open_ledger
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.embeddings.tokens import token_counter
from tax_rag.evals.chunk_sizes import MAIN_BUDGET, chars_to_right, has_answer
from tax_rag.evals.metrics import difference_interval, first_right, mrr_at, recall_at
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.runs import append_runs, current_commit
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import CANDIDATES, HYBRID_WEIGHTS, RRF_K, fuse
from tax_rag.retrieval.results import SearchResult
from tax_rag.store.memory import MemoryStore

EQUAL = {"rrf_k": 60, "weights": (0.5, 0.5)}
CHOSEN = {"rrf_k": RRF_K, "weights": HYBRID_WEIGHTS}


class Step(NamedTuple):
    name: str
    chunks: str
    words: str | None  # None: without BM25
    fusion: dict | None  # None: one search alone


OLD, NEW = "tree-2000-200", "tree-1000-100"
STEPS = (
    Step("BM25, words as written", OLD, "forms", None),
    Step("vector search", OLD, None, None),
    Step("hybrid, equal weights", OLD, "forms", EQUAL),
    Step("+ dictionary forms of words", OLD, "lemmas", EQUAL),
    Step("+ weights 0.6 / 0.4, constant 10", OLD, "lemmas", CHOSEN),
    Step("+ chunks of 1,000 characters", NEW, "lemmas", CHOSEN),
    Step("final without vector search", NEW, "lemmas", None),
    Step("final without BM25", NEW, None, None),
)
# Each change against the step before it, then the whole way and the parts of the final.
COMPARISONS = ((0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (6, 5), (7, 5))


class Measured(NamedTuple):
    places: list[int | None]
    page: np.ndarray  # Is the right page within the budget, per question
    answer: np.ndarray  # The same for the answer, only for questions that can be checked


def measure(
    questions: Sequence[UnlpQuestion],
    results: Sequence[Sequence[SearchResult]],
    checkable: Sequence[bool],
) -> Measured:
    asked = list(zip(questions, results, strict=True))
    page = [chars_to_right(r, q.is_on_page) <= MAIN_BUDGET for q, r in asked]
    answer = [chars_to_right(r, lambda c, q=q: has_answer(q, c)) <= MAIN_BUDGET for q, r in asked]
    return Measured(
        places=[first_right(r, q.is_on_page) for q, r in asked],
        page=np.array(page),
        answer=np.array(answer)[list(checkable)],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.final")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--pay", action="store_true", help="make missing question vectors")
    parser.add_argument("--dataset", default="unlp-dev", help="start of the chunk file names")
    parser.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("results/final.jsonl"))
    args = parser.parse_args(argv)

    truststore.inject_into_ssl()  # Trust the certificates of the operating system
    settings = load_settings()
    model = settings.require("embeddings")
    folder = model_folder(args.embeddings_dir, model)

    questions = read_questions(args.questions)
    split = split_documents(questions)
    questions = [q for q in questions if split[q.doc_id] == args.split]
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

    files, searches = {}, {}
    for config in (OLD, NEW):
        name = f"{args.dataset}_{config}"
        files[config] = chunks = read_records(Chunk, args.chunks_dir / f"{name}.jsonl")
        vectors = load_vectors(folder / f"{name}.parquet", chunks, model)
        searches[config, None] = DenseRetriever(saved, MemoryStore(chunks, vectors))
        for words in ("forms", "lemmas"):
            searches[config, words] = BM25Retriever(chunks, words=words)
    checkable = [
        all(any(has_answer(q, chunk) for chunk in chunks) for chunks in files.values())
        for q in questions
    ]

    common = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "dataset": f"unlp-2026-{args.split}",
        "questions": len(questions),
        "questions_with_answer": sum(checkable),
    }
    print(f"{args.split}: {len(questions)} questions, {sum(checkable)} with a checkable answer")
    runs = []
    for query, texts in queries.items():
        measured = []
        for step in STEPS:
            first = searches[step.chunks, step.words]
            results = [first.search(text, CANDIDATES) for text in texts]
            if step.fusion:
                dense = searches[step.chunks, None]
                results = [
                    fuse((found, dense.search(text, CANDIDATES)), CANDIDATES, **step.fusion)
                    for found, text in zip(results, texts, strict=True)
                ]
            values = measure(questions, results, checkable)
            measured.append(values)
            metrics = {f"recall@{k}": recall_at(values.places, k) for k in (1, 5, 10, 50)}
            metrics["mrr@10"] = mrr_at(values.places, 10)
            metrics[f"page recall@{MAIN_BUDGET} chars"] = values.page.mean()
            metrics[f"answer recall@{MAIN_BUDGET} chars"] = values.answer.mean()
            for domain in sorted({q.domain for q in questions}):
                own = np.array([q.domain == domain for q in questions])
                metrics[f"{domain} page recall@{MAIN_BUDGET} chars"] = values.page[own].mean()
            config = {"step": step.name, "query": query, "chunks": step.chunks}
            config |= {"words": step.words, "fusion": step.fusion, "embeddings": model}
            metrics = {name: round(float(value), 4) for name, value in metrics.items()}
            runs.append({**common, "config": config, "metrics": metrics})
        _print(query, runs[-len(STEPS) :], measured, [q.doc_id for q in questions])
    runs[0] |= {"tokens": tokens, "cost_usd": round(cost, 6)}
    append_runs(args.output, runs)
    print(f"\nTokens: {tokens:,}, price: ${cost:.4f}. Saved to {args.output}")


def _print(
    query: str, runs: Sequence[dict], measured: Sequence[Measured], documents: list[str]
) -> None:
    names = list(runs[0]["metrics"])
    print(f"\nQuery: {query}\n\n| Step | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for run in runs:
        values = " | ".join(f"{run['metrics'][name]:.3f}" for name in names)
        print(f"| {run['config']['step']} | {values} |")
    print(f"\nChange of page recall@{MAIN_BUDGET} chars, with a 95% interval over documents:")
    for before, after in COMPARISONS:
        first, second = measured[before].page, measured[after].page
        low, high = difference_interval(first, second, documents)
        print(
            f"  {STEPS[before].name} -> {STEPS[after].name}: "
            f"{second.mean() - first.mean():+.3f} ({low:+.3f} to {high:+.3f})"
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
