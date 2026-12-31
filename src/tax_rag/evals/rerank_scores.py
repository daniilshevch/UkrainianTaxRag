"""Usage: python -m tax_rag.evals.rerank_scores data/chunks/unlp-dev_tree-1000-100.jsonl

Lets the model of RAG_RERANKER read the candidates of the hybrid search for the UNLP
questions, in both modes, and saves the scores. It can be stopped and started again.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.parsing.blocks import read_records
from tax_rag.rerank.base import RERANK_CANDIDATES, make_scorer
from tax_rag.rerank.saved import SavedScores
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import HybridRetriever
from tax_rag.store.memory import MemoryStore


def scores_path(root: Path, reranker: str, chunks: Path) -> Path:
    return model_folder(root, reranker) / f"{chunks.stem}.jsonl"


def both_modes(questions: Sequence[UnlpQuestion]) -> list[str]:
    """Return the queries question by question, so a part of a run is useful too."""
    return [text for q in questions for text in (q.text, q.text_with_options)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.rerank_scores")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--candidates", type=int, default=RERANK_CANDIDATES)
    parser.add_argument("--limit", type=int, help="only the first questions, to try it out")
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/rerank"))
    args = parser.parse_args(argv)

    settings = load_settings()
    if settings.reranker == "none":
        parser.error("RAG_RERANKER is 'none': there is no model to ask")
    model = settings.require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    chunks = read_records(Chunk, args.chunks)
    vectors = load_vectors(folder / f"{args.chunks.stem}.parquet", chunks, model)
    saved_questions = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    search = HybridRetriever(
        BM25Retriever(chunks), DenseRetriever(saved_questions, MemoryStore(chunks, vectors))
    )
    questions = read_questions(args.questions)
    split = split_documents(questions)
    queries = both_modes([q for q in questions if split[q.doc_id] == args.split][: args.limit])
    # The search is fast, so all candidates are found before the slow part begins.
    texts = [[r.chunk.search_text for r in search.search(q, args.candidates)] for q in queries]

    path = scores_path(args.output_dir, settings.reranker, args.chunks)
    known = SavedScores(path)
    todo = [(q, t) for q, t in zip(queries, texts, strict=True) if known.missing(q, t)]
    print(f"{len(queries)} queries, {len(queries) - len(todo)} are ready. File: {path}", flush=True)
    if todo:
        scores = SavedScores(path, make_scorer(settings.reranker))
        start = time.monotonic()
        for done, (query, candidates) in enumerate(todo, start=1):
            scores.score(query, candidates)
            if done % 20 == 0 or done == len(todo):
                spent = time.monotonic() - start
                left = spent / done * (len(todo) - done)
                print(
                    f"{done} of {len(todo)}, {spent / done:.1f} s per query, "
                    f"{left / 60:.0f} min left",
                    flush=True,
                )
    known = SavedScores(path)
    absent = sum(len(known.missing(q, t)) for q, t in zip(queries, texts, strict=True))
    print(f"Finished: {sum(map(len, texts)):,} pairs, {absent} without a score", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
