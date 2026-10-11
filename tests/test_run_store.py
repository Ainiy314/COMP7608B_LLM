"""Saved runs: every run is written to disk with a summary (evaluation/run_store.py)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from evaluation import run_store
from evaluation.tasks import GroundTruth


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv(run_store.RUNS_DIR_ENV, str(tmp_path / "runs"))
    from backend.api.main import app

    return TestClient(app)


def _observation(step: int, tool: str, status: str = "success", **tool_input) -> dict:
    return {"step": step, "tool_name": tool, "status": status, "tool_input": tool_input}


def _check(step: int, passed: bool, failed: list[str] | None = None, scope: str = "step") -> dict:
    return {
        "step": step,
        "passed": passed,
        "scope": scope,
        "method": "+".join(failed or ["execution_status"]),
        "reason": "ok" if passed else "failed",
        "evidence": {} if passed else {"failed_checks": failed},
    }


def _revision(step: int) -> dict:
    return {"step": step, "trigger_reason": "failed", "action": "label"}


def test_an_api_run_is_saved_and_can_be_read_back(client: TestClient):
    assert client.get("/api/runs").json() == []

    body = client.post("/api/analyze", json={"task": "Describe the dataset", "dataset": {"kind": "sample"}}).json()

    runs = client.get("/api/runs").json()
    assert [r["run_id"] for r in runs] == [body["run_id"]]
    assert runs[0]["source"] == "ui"
    assert runs[0]["system"] == "full_system"
    assert runs[0]["tools"] == [o["tool_name"] for o in body["observations"]]

    saved = client.get(f"/api/runs/{body['run_id']}").json()
    assert saved["summary"]["run_id"] == body["run_id"]
    assert saved["response"]["trajectory"] == body["trajectory"]


def test_an_unknown_run_is_a_404(client: TestClient):
    assert client.get("/api/runs/no-such-run").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fsecrets").status_code == 404


def test_a_tool_error_and_a_rejected_result_are_different_triggers():
    log = {
        "observations": [
            _observation(1, "python_analysis", status="error", code="print(1)"),
            _observation(2, "python_analysis", code="result = 1"),
            _observation(3, "sql_analysis", query="SELECT 1"),
        ],
        "verifications": [
            _check(1, False, ["execution_status"]),
            _check(2, False, ["duplicate_sensitivity"]),
            _check(3, True),
        ],
        "revisions": [_revision(1), _revision(2)],
        "answer_attempts": [],
    }

    summary = run_store.summarize_run(log)

    first, second = summary["revisions"]
    assert (first["trigger"], first["response"]) == ("execution_error", "same_tool_new_arguments")
    assert (second["trigger"], second["response"], second["next_tool"]) == ("result_check", "different_tool", "sql_analysis")
    assert summary["counts"]["revisions_execution_error"] == 1
    assert summary["counts"]["revisions_result_check"] == 1
    assert summary["verification_driven_revision"] is True
    assert summary["revision_behaviour"] == {
        "retried_with_different_parameters": True,
        "selected_alternative_tool": True,
        "went_back_to_earlier_tool": False,
    }


def test_retries_after_tool_errors_alone_are_not_verification_driven():
    log = {
        "observations": [
            _observation(1, "python_analysis", status="error", code="print(1)"),
            _observation(2, "python_analysis", code="result = 1"),
        ],
        "verifications": [_check(1, False, ["execution_status"]), _check(2, True)],
        "revisions": [_revision(1)],
        "answer_attempts": [],
    }

    assert run_store.summarize_run(log)["verification_driven_revision"] is False


def test_a_rejected_answer_followed_by_a_correct_one_is_a_recovery():
    log = {
        "observations": [_observation(1, "python_analysis", code="a"), _observation(3, "python_analysis", code="b")],
        "verifications": [_check(1, True), _check(2, False, ["answer_grounding"], scope="final"), _check(3, True)],
        "revisions": [_revision(2)],
        "answer_attempts": [
            {"step": 2, "answer": "99", "accepted": False, "verified": False},
            {"step": 4, "answer": "42", "accepted": True, "verified": True},
        ],
    }

    summary = run_store.summarize_run(log, GroundTruth(type="number", value=42))

    assert summary["revisions"][0]["trigger"] == "answer_check"
    assert summary["counts"]["answers_rejected"] == 1
    assert (summary["first_answer_correct"], summary["final_answer_correct"], summary["recovered"]) == (False, True, True)
