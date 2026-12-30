"""Usage: python -m tax_rag.evals.chunk_sizes data/chunks/unlp-dev_tree-*.jsonl

Compares chunk sizes at an equal amount of text (decision 17). The found chunks are taken
in order while their total size stays within a budget of characters, context included:

    page recall@8000 chars   = share of questions with a chunk of the right page among them
    answer recall@8000 chars = the same, but the chunk must contain the correct answer

The second metric uses only questions whose answer is written on the right page word for
word. It is stricter: a small chunk may be from the right page and miss the answer.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import accumulate
from pathlib import Path

import numpy as np

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.evals.metrics import difference_interval
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.runs import append_runs, current_commit
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import CANDIDATES, HYBRID_WEIGHTS, RRF_K, fuse
from tax_rag.retrieval.results import SearchResult
from tax_rag.store.memory import MemoryStore

BUDGETS = (2000, 4000, 8000, 16000)
MAIN_BUDGET = 8000


def chars_to_right(results: Sequence[SearchResult], is_right: Callable[[Chunk], bool]) -> float:
    """Return how much text must be read to get the first right chunk, itself included."""
    sizes = accumulate(result.chunk.char_len for result in results)
    right = (size for result, size in zip(results, sizes, strict=True) if is_right(result.chunk))
    return next(right, float("inf"))


def has_answer(question: UnlpQuestion, chunk: Chunk) -> bool:
    answer = question.options[question.answer]
    return question.is_on_page(chunk) and _plain(answer) in _plain(chunk.text)


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.chunk_sizes")
    parser.add_argument("chunks", type=Path, nargs="+", help="the same files, cut differently")
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("results/chunk_sizes.jsonl"))
    args = parser.parse_args(argv)

    model = load_settings().require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    saved = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    questions = read_questions(args.questions)
    split = split_documents(questions)
    questions = [q for q in questions if split[q.doc_id] == "dev"]
    queries = {
        "question": [q.text for q in questions],
        "question + options": [q.text_with_options for q in questions],
    }
    files = {source.stem: read_records(Chunk, source) for source in args.chunks}
    # The same questions for all sizes, otherwise the numbers could not be compared.
    checkable = [
        all(any(has_answer(q, chunk) for chunk in chunks) for chunks in files.values())
        for q in questions
    ]
    common = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": current_commit(),
        "dataset": "unlp-2026-dev",
        "questions": len(questions),
        "questions_with_answer": sum(checkable),
    }

    runs = []
    needed: dict[tuple[str, str, str, str], np.ndarray] = {}  # Characters per question
    for name, chunks in files.items():
        vectors = load_vectors(folder / f"{name}.parquet", chunks, model)
        bm25, dense = BM25Retriever(chunks), DenseRetriever(saved, MemoryStore(chunks, vectors))
        for query, texts in queries.items():
            found = {
                "bm25": [bm25.search(text, CANDIDATES) for text in texts],
                "dense": [dense.search(text, CANDIDATES) for text in texts],
            }
            pairs = zip(found["bm25"], found["dense"], strict=True)
            found["hybrid"] = [fuse(pair, CANDIDATES) for pair in pairs]
            for method, results in found.items():
                asked = list(zip(questions, results, strict=True))
                page = np.array([chars_to_right(r, q.is_on_page) for q, r in asked])
                answer = np.array(
                    [chars_to_right(r, lambda c, q=q: has_answer(q, c)) for q, r in asked]
                )[checkable]
                needed[name, query, method, "page"] = page
                needed[name, query, method, "answer"] = answer
                metrics = {}
                for kind, sizes in (("page", page), ("answer", answer)):
                    for budget in BUDGETS:
                        value = float(np.mean(sizes <= budget))
                        metrics[f"{kind} recall@{budget} chars"] = round(value, 4)
                config = {"method": method, "query": query, "chunks": name, "embeddings": model}
                if method != "dense":
                    config |= bm25.config
                if method == "hybrid":
                    config |= {"rrf_k": RRF_K, "weights": HYBRID_WEIGHTS}
                runs.append({**common, "config": config, "metrics": metrics})
    append_runs(args.output, runs)

    print(f"{len(questions)} dev questions, {sum(checkable)} with a word for word answer")
    _print_tables(runs)
    _print_changes(list(files), needed, [q.doc_id for q in questions], checkable)
    print(f"\nSaved to {args.output}")


def _print_tables(runs: Sequence[dict]) -> None:
    for query in dict.fromkeys(run["config"]["query"] for run in runs):
        print(f"\nQuery: {query}\n")
        names = list(runs[0]["metrics"])
        print("| Chunks | Search | " + " | ".join(names) + " |")
        print("|---" * (len(names) + 2) + "|")
        for run in runs:
            if run["config"]["query"] == query:
                values = " | ".join(f"{run['metrics'][name]:.3f}" for name in names)
                print(f"| {run['config']['chunks']} | {run['config']['method']} | {values} |")


def _print_changes(
    names: list[str], needed: dict, documents: list[str], checkable: list[bool]
) -> None:
    print(f"\nHybrid, change of recall@{MAIN_BUDGET} chars with a 95% interval over documents:")
    groups = {
        "page": documents,
        "answer": [doc for doc, ok in zip(documents, checkable, strict=True) if ok],
    }
    for query, kind in ((q, k) for q in ("question", "question + options") for k in groups):
        for i, before in enumerate(names):
            for after in names[i + 1 :]:
                first, second = (
                    needed[name, query, "hybrid", kind] <= MAIN_BUDGET for name in (before, after)
                )
                low, high = difference_interval(first, second, groups[kind])
                change = second.mean() - first.mean()
                print(
                    f"  {query}, {kind}: {before} -> {after}: "
                    f"{change:+.3f} ({low:+.3f} to {high:+.3f})"
                )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
