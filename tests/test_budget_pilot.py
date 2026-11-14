from types import SimpleNamespace

import pytest

from scripts.run_budget_pilot import BudgetDeepSeek


def make_llm(tmp_path, create):
    llm = object.__new__(BudgetDeepSeek)
    llm.model, llm.temperature = "test", 0
    llm.spent_cny, llm.stopped = 0.0, False
    llm.ledger = tmp_path / "budget.jsonl"
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm


def test_budget_reserves_full_next_call_before_sending(tmp_path):
    llm = make_llm(tmp_path, lambda **kw: pytest.fail("must not call network"))
    llm.spent_cny = 2.99
    with pytest.raises(RuntimeError, match="budget guard"):
        llm.complete("system", "user")
    assert llm.stopped and not llm.ledger.exists()


def test_usage_and_truncation_are_recorded_before_stopping(tmp_path):
    def create(**kw):
        assert kw["max_tokens"] == 8192
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=8192),
                               choices=[SimpleNamespace(finish_reason="length")])
    llm = make_llm(tmp_path, create)
    with pytest.raises(RuntimeError, match="truncated"):
        llm.complete("system", "user")
    assert llm.stopped and llm.usage.completion_tokens == 8192
    assert llm.spent_cny == pytest.approx((100 * 2 + 8192 * 8) / 1_000_000)
    assert llm.ledger.exists()
