"""Usage: python -m tax_rag.evals.unlp_answers <tasks> --model <provider:model> [--pay]
       python -m tax_rag.evals.unlp_answers <tasks> --model openai:<name> --base-url <url>

Asks a model the prepared questions and saves its raw answers. With --base-url the model runs
on a server of our own (llama.cpp in Colab) and costs nothing; otherwise the price is shown
first, and nothing is sent without --pay.

Answers are written after each portion, and a repeated run skips what is already there, so
an interrupted session continues from the same place.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import tiktoken
import truststore
from langchain.chat_models import init_chat_model
from langchain_core.utils.function_calling import convert_to_openai_function

from tax_rag.config import load_settings
from tax_rag.costs import Payment, Price, open_ledger
from tax_rag.evals.unlp_tasks import Task
from tax_rag.generation.choice import Choice
from tax_rag.parsing.blocks import Record, read_records

MAX_OUTPUT_TOKENS = 800
USUAL_OUTPUT_TOKENS = 200  # Only for the estimate; real tokens are counted from the answers
FORMAT_TOKENS = 250  # The description of the answer format, which is sent with each prompt


class RawAnswer(Record):
    key: str  # Of the task
    model: str
    effort: str | None
    content: str  # JSON of `Choice`, or whatever the model returned instead
    input_tokens: int
    cached_tokens: int = 0
    output_tokens: int
    cost_usd: float = 0.0
    seconds: float


def ask(
    model: Any, task: Task, name: str, effort: str | None, payment: Payment, price: Price | None
) -> RawAnswer:
    """Send one prompt. The cost is set before the answer is read: a bad answer is paid for."""
    start = time.monotonic()
    message = model.invoke([tuple(m) for m in task.messages])
    usage = message.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
    cached = usage.get("input_token_details", {}).get("cache_read", 0) or 0
    tokens = {"input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]}
    if price:
        payment.cost = price.cost(**tokens, cached_tokens=cached)
        payment.details = {**tokens, "cached_tokens": cached}
    return RawAnswer(
        key=task.key,
        model=name,
        effort=effort,
        content=message.text,
        cached_tokens=cached,
        **tokens,
        cost_usd=round(payment.cost or 0.0, 8),
        seconds=round(time.monotonic() - start, 2),
    )


def append_answers(path: Path, answers: Sequence[RawAnswer]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.writelines(answer.model_dump_json() + "\n" for answer in answers)


def read_answers(path: Path) -> list[RawAnswer]:
    """Read the saved answers. A last line cut by a lost session is removed from the file."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        path.write_text(text, encoding="utf-8", newline="\n")
    return read_records(RawAnswer, path)


def count_prompt(task: Task) -> int:
    """Estimate the tokens. The tokenizer of a new model may differ a little."""
    encoding = tiktoken.get_encoding("o200k_base")
    return FORMAT_TOKENS + sum(
        len(encoding.encode(text, disallowed_special=())) for _, text in task.messages
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tax_rag.evals.unlp_answers")
    parser.add_argument("tasks", type=Path)
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--effort", help="how much the model thinks, for example none")
    parser.add_argument("--base-url", help="a server of our own: nothing is paid")
    parser.add_argument("--pay", action="store_true", help="send the prompts to a paid model")
    parser.add_argument("--max-cost", type=float, help="US dollars for this run")
    parser.add_argument("--limit", type=int, help="only the first prompts, to try it out")
    parser.add_argument("--portion", type=int, default=10, help="answers saved at once")
    parser.add_argument("--workers", type=int, default=4, help="requests at the same time")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    truststore.inject_into_ssl()  # Trust the certificates of the operating system
    saved = read_answers(args.output)
    if other := {(a.model, a.effort) for a in saved} - {(args.model, args.effort)}:
        parser.error(f"{args.output} has answers of another model: {other}")
    ready = {answer.key for answer in saved}
    tasks = read_records(Task, args.tasks)[: args.limit]
    todo = [task for task in tasks if task.key not in ready]
    print(f"{args.model}: {len(tasks)} prompts, {len(tasks) - len(todo)} are ready", flush=True)
    if not todo:
        return

    price, ledger, largest = None, None, {}
    if not args.base_url:
        prices = load_settings().llm_prices
        if args.model not in prices:
            parser.error(f"RAG_LLM_PRICES has no price for {args.model}")
        price = Price(**prices[args.model])
        sizes = {task.key: count_prompt(task) for task in todo}
        usual = sum(price.cost(size, USUAL_OUTPUT_TOKENS) for size in sizes.values())
        # A reserve of 10% for the difference between tokenizers
        largest = {k: price.cost(round(n * 1.1), MAX_OUTPUT_TOKENS) for k, n in sizes.items()}
        print(
            f"About {sum(sizes.values()):,} input tokens. Expected ${usual:.4f}, "
            f"at most ${sum(largest.values()):.4f}"
        )
        if not args.pay:
            print("Nothing was sent. Add --pay to ask the model.")
            return
        ledger = open_ledger(run_limit=args.max_cost)

    options: dict[str, Any] = (
        {"base_url": args.base_url, "api_key": "local"} if args.base_url else {}
    )
    if args.effort:
        options["reasoning_effort"] = args.effort
    # As a usual argument, the format makes the library raise an error when an answer is cut at
    # the limit. Such an answer is paid for, so it must be counted and saved like the others.
    options["extra_body"] = {"response_format": _response_format()}
    model = init_chat_model(
        args.model, max_tokens=MAX_OUTPUT_TOKENS, timeout=600, max_retries=2, **options
    )

    def answer(task: Task) -> RawAnswer:
        request = nullcontext(Payment())
        if ledger:
            request = ledger.request("UNLP answers", args.model, largest[task.key])
        with request as payment:
            return ask(model, task, args.model, args.effort, payment, price)

    start, done = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for first in range(0, len(todo), args.portion):
            futures = [pool.submit(answer, task) for task in todo[first : first + args.portion]]
            errors = [error for future in futures if (error := future.exception())]
            # Good answers of a portion are saved even if another one failed
            append_answers(args.output, [f.result() for f in futures if not f.exception()])
            if errors:
                raise errors[0]
            done += len(futures)
            left = (time.monotonic() - start) / done * (len(todo) - done) / 60
            spent = f", ${ledger.run_cost:.4f}" if ledger else ""
            print(f"{done} of {len(todo)}{spent}, {left:.0f} min left", flush=True)


def _response_format() -> dict:
    """Ask for JSON of this shape. Both the API and llama.cpp understand it."""
    schema = convert_to_openai_function(Choice, strict=True)["parameters"]
    return {
        "type": "json_schema",
        "json_schema": {"name": "Choice", "strict": True, "schema": schema},
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
