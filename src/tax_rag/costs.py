"""Usage: python -m tax_rag.costs

Shows what the project has spent. Every paid request is written to one file at once, and
no request is sent if it could take the total over the limit from RAG_BUDGET.
"""

import json
import sys
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from tax_rag.config import load_settings
from tax_rag.parsing.blocks import Record

COSTS_FILE = Path("results/costs.jsonl")


class BudgetError(RuntimeError):
    """The next request could cost more than is left."""


class Price(Record):
    """US dollars per million tokens, from the price list of the provider."""

    input: float
    cached: float  # A beginning of a prompt that the provider has seen shortly before
    output: float

    def cost(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        """`cached_tokens` are a part of `input_tokens`, as the providers report them."""
        fresh = input_tokens - cached_tokens
        total = fresh * self.input + cached_tokens * self.cached + output_tokens * self.output
        return total / 1e6


class Payment:
    """One request. `cost` is set when the answer has come."""

    def __init__(self) -> None:
        self.cost: float | None = None
        self.details: dict = {}


class Ledger:
    """Counts the money of all runs, and optionally of this run with its own limit."""

    def __init__(
        self, limit: float, *, run_limit: float | None = None, path: Path = COSTS_FILE
    ) -> None:
        self._path = path
        self._limit = limit
        self._run_limit = run_limit
        self._before = sum(entry["cost_usd"] for entry in read_costs(path))
        self.run_cost = 0.0
        self._reserved = 0.0  # The largest possible cost of requests that are on the way
        self._lock = threading.Lock()

    @property
    def total(self) -> float:
        return self._before + self.run_cost

    @contextmanager
    def request(self, task: str, model: str, largest_cost: float) -> Iterator[Payment]:
        """Allow one request and write down what it cost.

        `largest_cost` must not be less than the real cost: the limit is checked before
        sending. A request that failed is not written down, because it is not paid for.
        """
        with self._lock:
            self._check(largest_cost)
            self._reserved += largest_cost
        payment = Payment()
        try:
            yield payment
        finally:
            with self._lock:
                self._reserved -= largest_cost
                if payment.cost is not None:
                    self.run_cost += payment.cost
                    self._write(task, model, payment)

    def _check(self, cost: float) -> None:
        planned = self._reserved + cost
        if self.total + planned > self._limit:
            raise BudgetError(
                f"Stopped: ${self.total:.4f} is spent, the next requests may cost "
                f"${planned:.4f}, and the limit of the project is ${self._limit:.2f} (RAG_BUDGET)."
            )
        if self._run_limit is not None and self.run_cost + planned > self._run_limit:
            raise BudgetError(
                f"Stopped: this run has spent ${self.run_cost:.4f}, the next requests may cost "
                f"${planned:.4f}, and the limit of the run is ${self._run_limit:.4f}."
            )

    def _write(self, task: str, model: str, payment: Payment) -> None:
        entry = {
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "task": task,
            "model": model,
            **payment.details,
            "cost_usd": round(payment.cost, 8),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def open_ledger(run_limit: float | None = None) -> Ledger:
    """Without RAG_BUDGET this is an error, so nothing can be paid without a limit."""
    return Ledger(float(load_settings().require("budget")), run_limit=run_limit)


def read_costs(path: Path = COSTS_FILE) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    by_task: dict[tuple[str, str], list[float]] = defaultdict(list)
    for entry in read_costs():
        by_task[entry["task"], entry["model"]].append(entry["cost_usd"])
    for (task, model), costs in by_task.items():
        print(f"${sum(costs):.4f}  {len(costs):>5} requests  {task}, {model}")
    total = sum(map(sum, by_task.values()))
    limit = float(load_settings().require("budget"))
    print(f"\n${total:.4f} of ${limit:.2f}, ${limit - total:.4f} is left")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
