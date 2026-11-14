import json
from pathlib import Path

import pytest

from scripts import run_confirmation as runner
from scripts.summarize_confirmation import summarize, chart_audit
from evaluation.metrics import RunRecord


def test_resume_freezes_budget_code_and_records(tmp_path):
    out = tmp_path / "run"
    runner.prepare(out, 1.0)
    prefix = b'{"retained": true}\n'
    (out / "records.jsonl").write_bytes(prefix)
    runner.prepare(out, 1.0, resume=True)
    assert (out / "records.jsonl").read_bytes() == prefix
    with pytest.raises(ValueError, match="changed"):
        runner.prepare(out, 2.0, resume=True)
    frozen = json.loads((out / "frozen.json").read_text())
    frozen["sha256"]["agent/core.py"] = "changed"
    (out / "frozen.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="changed"):
        runner.prepare(out, 1.0, resume=True)


def test_resume_cost_comes_from_cumulative_ledger(tmp_path):
    ledger = tmp_path / "ledger"
    ledger.write_text('\n'.join(json.dumps(x) for x in [
        {"input": 100, "output": 20, "conservative_cny": 0.1},
        {"input": 200, "output": 40, "conservative_cny": 0.3}]))
    cost, usage = runner.read_ledger(ledger)
    assert cost == 0.3 and usage["calls"] == 2
    assert usage["prompt_tokens"] == 300 and usage["completion_tokens"] == 60


def test_summary_keeps_failure_and_rejects_duplicate_identity(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"systems": [{"name": "control"}, {"name": "review"}], "repeats": 1}))
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [{"task_id": "C01", "category": "aggregation"}]}))
    rows = [RunRecord(task_id="C01", category="aggregation", system=s, repeat=0, seed=0, valid_tools=[], error="connection failure").to_dict() for s in ("control", "review")]
    (tmp_path / "records.jsonl").write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result = summarize(tmp_path)
    assert result["complete"] and result["by_system"]["review"]["primary"]["mean"] == 0
    with (tmp_path / "records.jsonl").open("a") as handle:
        handle.write(json.dumps(rows[0])+'\n')
    with pytest.raises(ValueError, match="duplicate"):
        summarize(tmp_path)


def test_chart_audit_rejects_wrong_coordinates_even_with_right_count():
    task = json.loads((runner.ROOT / "data/confirmation_v1/tasks.json").read_text())["tasks"][16]
    record = RunRecord(task_id=task["task_id"], category="visualization", system="mock", repeat=0, seed=0, valid_tools=[],
        trajectory={"observations": [{"tool_name": "visualization", "status": "success", "step": 1,
            "tool_input": {"kind": "scatter", "x": "reading", "y": "row_id"}, "data": {"n": 31, "r": 0}}]})
    assert not chart_audit(record, task)["summary_matches"]


def test_failed_request_reserves_unknown_cost(tmp_path, monkeypatch):
    llm = object.__new__(runner.ConfirmationBudget)
    llm.spent_cny, llm.stopped, llm.ceiling_cny = 0, False, 1
    llm.ledger = tmp_path / "budget.jsonl"
    def fail(*args):
        raise RuntimeError("connection failed")
    monkeypatch.setattr(runner.BudgetDeepSeek, "complete", fail)
    with pytest.raises(RuntimeError):
        llm.complete("s", "u")
    assert llm.spent_cny > 0
    assert json.loads(llm.ledger.read_text())["usage_unknown"]
    assert runner.read_ledger(llm.ledger)[0] == llm.spent_cny
