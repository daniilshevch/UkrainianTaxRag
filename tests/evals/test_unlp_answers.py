import json
from types import SimpleNamespace

import pytest

from tax_rag.costs import BudgetError, read_costs
from tax_rag.evals import unlp_answers as command
from tax_rag.evals.unlp_tasks import Task
from tax_rag.parsing.blocks import write_records

PRICES = '{"fake:m": {"input": 1, "cached": 0.1, "output": 10}}'


class FakeModel:
    """Answers each prompt with its own text, or fails on a chosen one."""

    def __init__(self):
        self.sent = []
        self.fail_on = None

    def invoke(self, messages):
        question = messages[-1][1]
        if question == self.fail_on:
            raise ConnectionError
        self.sent.append(question)
        usage = {
            "input_tokens": 1000,
            "output_tokens": 100,
            "input_token_details": {"cache_read": 400},
        }
        return SimpleNamespace(text=f"answer to {question}", usage_metadata=usage)


@pytest.fixture
def model(monkeypatch, tmp_path):
    fake = FakeModel()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_LLM_PRICES", PRICES)
    monkeypatch.setenv("RAG_BUDGET", "1")
    monkeypatch.setattr(command, "init_chat_model", lambda *args, **options: fake)
    monkeypatch.setattr(command, "count_prompt", lambda task: 1000)
    monkeypatch.setattr(command.truststore, "inject_into_ssl", lambda: None)
    tasks = [
        Task(
            question_id=str(n),
            mode="question",
            context_chars=8000,
            chunk_ids=("c",),
            messages=(("system", "s"), ("human", f"q{n}")),
        )
        for n in range(5)
    ]
    write_records(tasks, tmp_path / "tasks.jsonl")
    return fake


def run(*arguments):
    command.main(["tasks.jsonl", "--model", "fake:m", "--output", "out.jsonl", *arguments])


def test_only_the_price_is_shown_without_pay(model, capsys):
    run()
    assert model.sent == []
    # 5 prompts: 1,000 tokens at $1 and 200 at $10 per million
    assert "Expected $0.0150" in capsys.readouterr().out


def test_the_real_cost_is_written_for_each_answer(model, tmp_path):
    run("--pay")
    answers = command.read_answers(tmp_path / "out.jsonl")
    assert [a.key for a in answers] == [f"{n}|question|8000" for n in range(5)]
    assert answers[0].content == "answer to q0"
    # 600 fresh, 400 cached and 100 output tokens
    assert answers[0].cost_usd == pytest.approx(0.00164)
    costs = read_costs(tmp_path / "results/costs.jsonl")
    assert sum(entry["cost_usd"] for entry in costs) == pytest.approx(5 * 0.00164)


def test_an_interrupted_run_continues(model, tmp_path):
    model.fail_on = "q3"
    with pytest.raises(ConnectionError):
        run("--pay", "--portion", "2", "--workers", "1")
    path = tmp_path / "out.jsonl"
    assert len(command.read_answers(path)) == 3  # q2 is saved, though q3 of its portion failed
    with path.open("a", encoding="utf-8") as file:
        file.write('{"key": "3|que')  # The session was lost in the middle of a line
    model.fail_on = None
    run("--pay", "--portion", "2", "--workers", "1")
    assert model.sent == ["q0", "q1", "q2", "q3", "q4"]  # Nothing was asked twice
    assert len(command.read_answers(path)) == 5


def test_the_run_stops_at_its_own_limit(model, tmp_path):
    with pytest.raises(BudgetError):
        run("--pay", "--max-cost", "0.012", "--portion", "1", "--workers", "1")
    assert 0 < len(model.sent) < 5
    assert len(command.read_answers(tmp_path / "out.jsonl")) == len(model.sent)


def test_a_server_of_our_own_costs_nothing(model, monkeypatch, tmp_path):
    monkeypatch.delenv("RAG_BUDGET")
    run("--base-url", "http://localhost:8080/v1")
    assert len(model.sent) == 5
    assert read_costs(tmp_path / "results/costs.jsonl") == []


def test_answers_of_two_models_are_not_mixed(model):
    run("--pay")
    with pytest.raises(SystemExit):
        run("--pay", "--effort", "low")


def test_a_model_without_a_price_is_refused(model):
    with pytest.raises(SystemExit):
        command.main(["tasks.jsonl", "--model", "fake:other", "--output", "o.jsonl", "--pay"])


def test_the_format_has_no_notes_for_developers():
    schema = json.dumps(command._response_format(), ensure_ascii=False)
    assert "Літера відповіді" in schema
    assert '"additionalProperties": false' in schema
    assert "docstring" not in schema and "model" not in schema
