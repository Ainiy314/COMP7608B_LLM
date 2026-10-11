"""`POST /api/analyze` returns the answer, the step trajectory and the analysis
state; and the frontend's fixtures are real responses that still match it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.llm import MockLLM
from backend.api import service
from backend.api.schemas import AnalyzeRequest, AnalyzeResponse, DatasetSource
from tests.support.frontend_fixture import FIXTURE_DIR, build_fixtures


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")  # deterministic demo trajectory; no API key needed
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    from backend.api.main import app

    return TestClient(app)


def _analyze(client: TestClient, task: str = "Describe the dataset") -> dict:
    response = client.post("/api/analyze", json={"task": task, "dataset": {"kind": "sample"}})
    assert response.status_code == 200
    return response.json()


def test_response_contains_answer_trajectory_and_analysis_state(client: TestClient):
    body = _analyze(client)

    assert {"answer", "trajectory", "analysis_state", "cost"} <= body.keys()
    assert body["answer"]["text"] == body["final_answer"] and body["answer"]["text"]
    # The offline demo answer is a notice with no number and no declared source step, so
    # its source cannot be determined: it is returned, and not reported as a pass.
    assert body["answer"]["outcome"] == "unable_to_check" and body["answer"]["verified"] is None
    assert body["answer"]["provenance"]["status"] == "undetermined"
    assert body["answer"]["provenance"]["declared_source_steps"] is None

    steps = body["trajectory"]
    assert [(s["step_index"], s["step_type"]) for s in steps] == [
        (0, "task_understanding"), (1, "tool_action"), (2, "final_answer"),
    ]
    assert steps[1]["tool_name"] == "data_inspection" and steps[1]["title"] == "Data Inspection"
    assert steps[1]["observation"]["view"] and steps[1]["state_update"]["new_findings"]

    state = body["analysis_state"]
    assert state["original_task"] == "Describe the dataset"
    assert [a["tool"] for a in state["completed_actions"]] == ["data_inspection"]
    assert state["verification_status"]["last_step_check"] == "PASS"


def test_trajectory_agrees_with_the_legacy_record_lists(client: TestClient):
    body = _analyze(client)
    tool_steps = [s for s in body["trajectory"] if s["step_type"] == "tool_action"]

    assert [s["step_index"] for s in tool_steps] == [o["step"] for o in body["observations"]]
    assert [s["tool_name"] for s in tool_steps] == [o["tool_name"] for o in body["observations"]]
    assert [s["selection"]["selected_tool"] for s in tool_steps] == [
        sel["selected_tool"] for sel in body["tool_selections"] if sel["selected_tool"] != "(none)"
    ]
    assert body["step_count"] == body["trajectory"][-1]["step_index"]
    for legacy in ("tool_selections", "observations", "verifications", "revisions", "events", "artifacts", "failures"):
        assert legacy in body  # existing clients keep working


def test_response_is_json_serializable_and_matches_the_schema(client: TestClient):
    body = _analyze(client)
    json.dumps(body)
    AnalyzeResponse.model_validate(body)


def test_response_does_not_leak_keys_prompts_or_the_dataframe(client: TestClient, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-secret-value")
    text = json.dumps(_analyze(client))
    for forbidden in ("sk-test-secret-value", "AVAILABLE TOOLS", "CURRENT ANALYSIS STATE", "tool-selection component"):
        assert forbidden not in text


def test_disabling_verification_shows_up_in_the_trajectory(client: TestClient):
    response = client.post(
        "/api/analyze",
        json={"task": "task", "dataset": {"kind": "sample"}, "config": {"verification_enabled": False}},
    )
    steps = response.json()["trajectory"]
    assert all(s["verification"] is None for s in steps)
    assert steps[-1]["answer"]["verified"] is None


def test_a_plot_artifact_is_returned_as_a_web_url_on_its_step():
    responses = [
        json.dumps({"objective": "plot", "expected_output": "a plot", "candidate_operations": [], "ambiguities": []}),
        json.dumps({"action": "call_tool", "selected_tool": "visualization", "arguments": {"kind": "histogram", "x": "sales"}, "reason": "plot"}),
        json.dumps({"action": "final_answer", "final_answer": "Plotted.", "reason": "done"}),
    ]
    response = service.run_analysis(AnalyzeRequest(task="plot sales", dataset=DatasetSource(kind="sample")), llm=MockLLM(responses))

    [plot_step] = [s for s in response.trajectory if s.tool_name == "visualization"]
    [url] = plot_step.observation.artifacts
    assert url.startswith("/artifacts/histogram_") and url.endswith(".png")
    assert response.analysis_state.artifacts == [url]
    assert response.artifacts == [url]


# ---- the frontend fixtures are real API responses ------------------------------------------------------------


FIXTURE_FILES = sorted(FIXTURE_DIR.glob("*.json"))


def test_the_expected_fixtures_exist():
    assert {p.stem for p in FIXTURE_FILES} == {"trajectory_recovery", "trajectory_plot", "trajectory_rejected_answer"}


@pytest.fixture(scope="module")
def fresh() -> dict[str, dict]:
    return build_fixtures()


@pytest.mark.parametrize("path", FIXTURE_FILES, ids=lambda p: p.stem)
def test_fixture_matches_the_current_api_schema_and_step_structure(path: Path, fresh):
    committed = json.loads(path.read_text(encoding="utf-8"))
    AnalyzeResponse.model_validate(committed)

    current = fresh[path.stem]
    assert committed.keys() == current.keys()
    assert committed["analysis_state"].keys() == current["analysis_state"].keys()
    signature = lambda payload: [(s["step_index"], s["step_type"], s["tool_name"], s["status"]) for s in payload["trajectory"]]  # noqa: E731
    assert signature(committed) == signature(current), "fixture is stale: run `python -m tests.support.frontend_fixture`"
    for old, new in zip(committed["trajectory"], current["trajectory"]):
        assert old.keys() == new.keys()


def test_fixtures_together_cover_every_status_the_ui_renders(fresh):
    statuses = {s["status"] for payload in fresh.values() for s in payload["trajectory"]}
    # "verification_failed" and "not_checked" are rendered too; the frontend tests cover them with edited steps.
    assert {"completed", "failed", "unstable", "rejected"} <= statuses
    types = {s["step_type"] for payload in fresh.values() for s in payload["trajectory"]}
    assert types == {"task_understanding", "tool_action", "final_answer"}
