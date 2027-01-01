from concurrent.futures import ThreadPoolExecutor

import pytest

from tax_rag import costs
from tax_rag.config import MissingSettingError
from tax_rag.costs import BudgetError, Ledger, Price, read_costs


def pay(ledger, cost, largest=None):
    with ledger.request("task", "fake:m", largest or cost) as payment:
        payment.cost = cost


def test_price_of_a_request():
    price = Price(input=0.75, cached=0.075, output=4.5)
    # 1,000 fresh, 2,000 cached and 100 output tokens: 750 + 150 + 450 dollars per million
    assert price.cost(3000, 100, cached_tokens=2000) == pytest.approx(0.00135)


def test_money_of_earlier_runs_is_counted(tmp_path):
    path = tmp_path / "costs.jsonl"
    pay(Ledger(1.0, path=path), 0.6)
    ledger = Ledger(1.0, path=path)
    assert ledger.total == 0.6
    with pytest.raises(BudgetError, match="RAG_BUDGET"):
        pay(ledger, 0.5)
    pay(ledger, 0.4)
    assert [entry["cost_usd"] for entry in read_costs(path)] == [0.6, 0.4]


def test_the_largest_possible_cost_is_checked_before_sending(tmp_path):
    ledger = Ledger(1.0, path=tmp_path / "costs.jsonl")
    sent = []
    with pytest.raises(BudgetError), ledger.request("task", "fake:m", 1.1):
        sent.append("request")
    assert sent == []


def test_a_run_has_its_own_limit(tmp_path):
    ledger = Ledger(10.0, run_limit=0.5, path=tmp_path / "costs.jsonl")
    pay(ledger, 0.3)
    with pytest.raises(BudgetError, match="limit of the run"):
        pay(ledger, 0.3)


def test_a_failed_request_is_not_written_and_frees_its_money(tmp_path):
    ledger = Ledger(1.0, path=tmp_path / "costs.jsonl")
    with pytest.raises(ConnectionError), ledger.request("task", "fake:m", 0.9):
        raise ConnectionError
    assert read_costs(tmp_path / "costs.jsonl") == []
    pay(ledger, 0.9)


def test_requests_sent_together_cannot_exceed_the_limit(tmp_path):
    ledger = Ledger(1.0, path=tmp_path / "costs.jsonl")

    def send(_):
        try:
            pay(ledger, 0.1)
        except BudgetError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(send, range(50))) in (9, 10)  # 10 * 0.1 may round above 1
    assert ledger.total <= 1.0


def test_nothing_is_paid_without_a_limit(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_BUDGET", raising=False)
    with pytest.raises(MissingSettingError, match="RAG_BUDGET"):
        costs.open_ledger()
