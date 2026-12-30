"""Usage: python -m tax_rag.evals.fusion_grid data/chunks/unlp-dev_tree-2000-200.jsonl

Tries all combinations of the fusion settings on the dev questions and saves every result.
The test questions are never used here. Run `tax_rag.evals.search` first: it makes the
vectors of the questions.
"""

import argparse
import csv
import itertools
import sys
from collections.abc import Sequence
from pathlib import Path

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.evals.metrics import mrr_at, recall_at
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import rrf_scores
from tax_rag.store.memory import MemoryStore

CANDIDATES = (20, 50, 100)
RRF_K = (0, 5, 10, 20, 60)
BM25_WEIGHTS = tuple(step / 10 for step in range(11))

Pair = tuple[list[str], list[str]]  # Ids found by BM25 and by vector search


def try_all(questions: Sequence[UnlpQuestion], found: Sequence[Pair], right: Sequence[set[str]]):
    """Yield a row of metrics for each combination. `right` has the right ids per question."""
    for candidates, rrf_k, weight in itertools.product(CANDIDATES, RRF_K, BM25_WEIGHTS):
        weights = (weight, round(1 - weight, 1))
        places = []
        for lists, own in zip(found, right, strict=True):
            cut = [ids[:candidates] for ids in lists]
            order = rrf_scores(cut, rrf_k=rrf_k, weights=weights)
            places.append(next((n for n, key in enumerate(order, 1) if key in own), None))
        row = {"candidates": candidates, "rrf_k": rrf_k, "bm25_weight": weight}
        row |= {f"recall@{k}": recall_at(places, k) for k in (1, 3, 5, 10)}
        row["mrr@10"] = mrr_at(places, 10)
        # Only to understand the result: the setting is chosen for all questions together.
        for domain in sorted({q.domain for q in questions}):
            of_domain = [p for q, p in zip(questions, places, strict=True) if q.domain == domain]
            row[f"{domain} recall@5"] = recall_at(of_domain, 5)
        yield {name: round(value, 4) for name, value in row.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.fusion_grid")
    parser.add_argument("chunks", type=Path)
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output", type=Path, default=Path("results/fusion_grid.csv"))
    args = parser.parse_args(argv)

    model = load_settings().require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    chunks = read_records(Chunk, args.chunks)
    vectors = load_vectors(folder / f"{args.chunks.stem}.parquet", chunks, model)
    saved = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    bm25, dense = BM25Retriever(chunks), DenseRetriever(saved, MemoryStore(chunks, vectors))

    questions = read_questions(args.questions)
    split = split_documents(questions)
    questions = [q for q in questions if split[q.doc_id] == "dev"]
    right = [{c.chunk_id for c in chunks if q.is_on_page(c)} for q in questions]

    rows = []
    for query in ("question", "question + options"):
        texts = [q.text if query == "question" else q.text_with_options for q in questions]
        found = [
            tuple(
                [r.chunk.chunk_id for r in s.search(text, max(CANDIDATES))] for s in (bm25, dense)
            )
            for text in texts
        ]
        rows += [{"query": query, **row} for row in try_all(questions, found, right)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(questions)} dev questions, {len(rows)} results saved to {args.output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
