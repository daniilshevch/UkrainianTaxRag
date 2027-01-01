"""Usage: python -m tax_rag.evals.unlp_tasks <chunks> --split dev --reranker <name>

Prepares the prompts for the UNLP questions: final search, reranker with saved scores, the
best chunks within the budget. The same file goes to an API and to a local model in Colab,
which then needs neither the search nor the documents. It has texts of UNLP: keep it private.
"""

import argparse
import hashlib
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from tax_rag.chunking.chunks import Chunk
from tax_rag.config import load_settings
from tax_rag.embeddings.files import load_vectors, model_folder
from tax_rag.evals.question_vectors import SavedQuestions
from tax_rag.evals.rerank_scores import scores_path
from tax_rag.evals.rerankers import rerank_first
from tax_rag.evals.unlp import UnlpQuestion, read_questions, split_documents
from tax_rag.generation.choice import build_choice_prompt
from tax_rag.generation.prompt import within_budget
from tax_rag.parsing.blocks import Record, read_records, write_records
from tax_rag.rerank.base import RERANK_CANDIDATES
from tax_rag.rerank.saved import SavedScores
from tax_rag.retrieval.bm25 import BM25Retriever
from tax_rag.retrieval.dense import DenseRetriever
from tax_rag.retrieval.fusion import CANDIDATES, HybridRetriever
from tax_rag.store.memory import MemoryStore

MODES = ("question", "question + options")


class Task(Record):
    """One prompt. The right answer is not here, so the file cannot leak it to a model."""

    question_id: str
    mode: str  # What the search was given. The prompt always has the options.
    context_chars: int
    chunk_ids: tuple[str, ...]  # Sources in the order of the prompt
    messages: tuple[tuple[str, str], ...]

    @property
    def key(self) -> str:
        return f"{self.question_id}|{self.mode}|{self.context_chars}"


def choose_sample(questions: Sequence[UnlpQuestion], size: int) -> list[UnlpQuestion]:
    """Take a fixed sample with the same share of each domain as in all questions.

    A hash of the id gives an order that does not depend on the content, and a larger sample
    contains the smaller one.
    """
    if size >= len(questions):
        return list(questions)
    by_domain = defaultdict(list)
    for question in questions:
        by_domain[question.domain].append(question)
    places = []
    for group in by_domain.values():
        ordered = sorted(group, key=lambda q: hashlib.sha256(q.question_id.encode()).hexdigest())
        places += [((i + 0.5) / len(group), q.domain, q) for i, q in enumerate(ordered)]
    chosen = {q.question_id for *_, q in sorted(places, key=lambda p: p[:2])[:size]}
    return [q for q in questions if q.question_id in chosen]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.unlp_tasks")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--reranker", required=True, help="as in RAG_RERANKER")
    parser.add_argument("--sample", type=int, help="only a part of the questions")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--context-chars", type=int, nargs="+", default=[8000])
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--scores-dir", type=Path, default=Path("data/rerank"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    model = load_settings().require("embeddings")
    folder = model_folder(args.embeddings_dir, model)
    chunks = read_records(Chunk, args.chunks)
    vectors = load_vectors(folder / f"{args.chunks.stem}.parquet", chunks, model)
    saved = SavedQuestions(folder / "questions" / "unlp.parquet", model)
    search = HybridRetriever(
        BM25Retriever(chunks), DenseRetriever(saved, MemoryStore(chunks, vectors))
    )
    scorer = SavedScores(scores_path(args.scores_dir, args.reranker, args.chunks))

    questions = read_questions(args.questions)
    split = split_documents(questions)
    questions = [q for q in questions if split[q.doc_id] == args.split]
    questions = choose_sample(questions, args.sample or len(questions))
    tasks = []
    for question in questions:
        for mode in args.modes:
            query = question.text if mode == "question" else question.text_with_options
            found = rerank_first(query, search.search(query, CANDIDATES), scorer, RERANK_CANDIDATES)
            for size in args.context_chars:
                sources = within_budget([result.chunk for result in found], size)
                messages = build_choice_prompt(question.text, question.options, sources)
                tasks.append(
                    Task(
                        question_id=question.question_id,
                        mode=mode,
                        context_chars=size,
                        chunk_ids=tuple(chunk.chunk_id for chunk in sources),
                        messages=tuple(messages),
                    )
                )
    write_records(tasks, args.output)
    print(f"{len(questions)} questions, {len(tasks)} prompts. Saved to {args.output}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
