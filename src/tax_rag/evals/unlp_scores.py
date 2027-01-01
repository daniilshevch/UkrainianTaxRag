"""Usage: python -m tax_rag.evals.unlp_scores <chunks> <tasks> <answers> [<answers> ...]

Scores saved answers with the metric of the UNLP 2026 shared task:

    0.5 * mean(a) + 0.25 * mean(d) + 0.25 * mean(p)

a = 1 for the right letter, d = 1 for the right document, and
p = 1 - |chosen page - right page| / pages of the document, or 0 in another document.
"""

import argparse
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pydantic import ValidationError

from tax_rag.chunking.chunks import Chunk
from tax_rag.evals.runs import append_runs, current_commit
from tax_rag.evals.unlp import UnlpQuestion, read_questions
from tax_rag.evals.unlp_answers import RawAnswer, read_answers
from tax_rag.evals.unlp_tasks import Task
from tax_rag.generation.choice import Choice
from tax_rag.generation.quotes import find_quote
from tax_rag.parsing.blocks import read_records


class Score(NamedTuple):
    answer: float
    document: float
    page: float
    top_page: float  # The page score if the best chunk of the search is always taken
    quotes: int
    valid_quotes: int
    readable: bool  # Was the answer in the right format?

    @property
    def total(self) -> float:
        return 0.5 * self.answer + 0.25 * self.document + 0.25 * self.page


def score_answer(question: UnlpQuestion, sources: Sequence[Chunk], content: str) -> Score:
    """The place is the source of the first valid quote, or the best chunk without one."""
    try:
        choice = Choice.model_validate_json(content)
    except ValidationError:
        choice = None
    proven = []
    for quote in choice.quotes if choice else ():
        if 1 <= quote.source <= len(sources):
            chunk = sources[quote.source - 1]
            if find_quote(quote.text, chunk.text):
                proven.append(chunk)
    place = proven[0] if proven else sources[0]
    return Score(
        answer=float(choice is not None and choice.letter == question.answer),
        document=float(question.is_in_document(place)),
        page=page_score(question, place),
        top_page=page_score(question, sources[0]),
        quotes=len(choice.quotes) if choice else 0,
        valid_quotes=len(proven),
        readable=choice is not None,
    )


def page_score(question: UnlpQuestion, place: Chunk) -> float:
    if not question.is_in_document(place):
        return 0.0
    return 1 - abs(place.page - question.page) / question.n_pages


def summarize(scores: Sequence[Score]) -> dict[str, float]:
    quotes = sum(s.quotes for s in scores)
    return {
        "metric": float(np.mean([s.total for s in scores])),
        "answer": float(np.mean([s.answer for s in scores])),
        "document": float(np.mean([s.document for s in scores])),
        "page": float(np.mean([s.page for s in scores])),
        "page of the best chunk": float(np.mean([s.top_page for s in scores])),
        "valid quotes": sum(s.valid_quotes for s in scores) / quotes if quotes else 0.0,
        "answers with a valid quote": float(np.mean([s.valid_quotes > 0 for s in scores])),
        "readable answers": float(np.mean([s.readable for s in scores])),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.unlp_scores")
    parser.add_argument("chunks", type=Path)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("answers", type=Path, nargs="+")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument(
        "--questions", type=Path, default=Path("research/raw/unlp_data_dev_questions.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("results/unlp_answers.jsonl"))
    args = parser.parse_args(argv)

    chunks = {chunk.chunk_id: chunk for chunk in read_records(Chunk, args.chunks)}
    questions = {q.question_id: q for q in read_questions(args.questions)}
    tasks = {task.key: task for task in read_records(Task, args.tasks)}
    runs = []
    for path in args.answers:
        answers = {answer.key: answer for answer in read_answers(path)}
        if missing := tasks.keys() - answers.keys():
            parser.error(f"{path} has no answer for {len(missing)} of {len(tasks)} prompts")
        runs += _score_file(tasks, answers, questions, chunks, args.split)
    append_runs(args.output, runs)
    _print(runs)
    print(f"\nSaved to {args.output}")


def _score_file(
    tasks: Mapping[str, Task],
    answers: Mapping[str, RawAnswer],
    questions: Mapping[str, UnlpQuestion],
    chunks: Mapping[str, Chunk],
    split: str,
) -> list[dict]:
    groups = defaultdict(list)
    for task in tasks.values():
        groups[task.mode, task.context_chars].append(task)
    runs = []
    for (mode, size), group in groups.items():
        given = [answers[task.key] for task in group]
        asked = [questions[task.question_id] for task in group]
        scores = [
            score_answer(q, [chunks[i] for i in task.chunk_ids], a.content)
            for q, task, a in zip(asked, group, given, strict=True)
        ]
        metrics = summarize(scores)
        for domain in sorted({q.domain for q in asked}):
            own = [s.total for s, q in zip(scores, asked, strict=True) if q.domain == domain]
            metrics[f"{domain} metric"] = float(np.mean(own))
        config = {"model": given[0].model, "effort": given[0].effort, "query": mode}
        runs.append(
            {
                "date": datetime.now().astimezone().isoformat(timespec="seconds"),
                "commit": current_commit(),
                "dataset": f"unlp-2026-{split}",
                "questions": len(group),
                "config": {**config, "context_chars": size},
                "metrics": {name: round(value, 4) for name, value in metrics.items()},
                "input_tokens": sum(a.input_tokens for a in given),
                "output_tokens": sum(a.output_tokens for a in given),
                "cost_usd": round(sum(a.cost_usd for a in given), 6),
                "seconds_per_answer": round(float(np.mean([a.seconds for a in given])), 2),
            }
        )
    return runs


def _print(runs: Sequence[dict]) -> None:
    names = list(runs[0]["metrics"])
    print("| Model | Query | Context | " + " | ".join(names) + " | Cost | Seconds |")
    print("|---" * (len(names) + 5) + "|")
    for run in runs:
        config = run["config"]
        values = " | ".join(f"{run['metrics'][name]:.3f}" for name in names)
        print(
            f"| {config['model']} | {config['query']} | {config['context_chars']} | {values} "
            f"| ${run['cost_usd']:.4f} | {run['seconds_per_answer']} |"
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
