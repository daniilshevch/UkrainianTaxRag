"""Results of evaluation runs: one line of JSON per method, with all its settings."""

import json
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

RECALL_AT = (1, 3, 5, 10, 50)
MRR_DEPTH = 10


def current_commit() -> str:
    """Return the short hash. "-dirty" means that the code had uncommitted changes."""
    command = ["git", "describe", "--always", "--dirty", "--exclude", "*"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unknown"


def append_runs(path: Path, runs: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for run in runs:
            file.write(json.dumps(run, ensure_ascii=False) + "\n")


def format_table(runs: Sequence[dict]) -> str:
    """Make a Markdown table with the metrics of the right page."""
    names = [f"recall@{k}" for k in RECALL_AT] + [f"mrr@{MRR_DEPTH}", "document recall@5"]
    lines = [
        "| Search | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    for run in runs:
        values = " | ".join(f"{run['metrics'][name]:.3f}" for name in names)
        lines.append(f"| {run['config']['method']} | {values} |")
    return "\n".join(lines)
