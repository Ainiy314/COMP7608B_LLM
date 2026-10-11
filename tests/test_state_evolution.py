"""AnalysisState is an evolving analysis state, not only a trajectory log."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from agent.state_update import update_after_observation, update_after_verification
from agent.verifier import Verifier
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT


@pytest.fixture(scope="module")
def dirty_df() -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / "data" / "dirty_sales.csv")


def _act(state: AnalysisState, tool: str, arguments: dict):
    state.next_step()
    return ToolExecutor(ToolRegistry()).execute(state, tool, arguments)


def test_completed_action_records_what_was_done_and_seen(sample_state: AnalysisState):
    sample_state.set_subtask("total the sales")
    _act(sample_state, "python_analysis", {"code": "result = round(df['sales'].sum(), 2)"})

    [action] = sample_state.completed_actions
    assert (action.step, action.tool, action.status) == (1, "python_analysis", "success")
    assert action.subtask == "total the sales"
    assert action.arguments == {"code": "result = round(df['sales'].sum(), 2)"}
    assert action.result_view == "scalar = 2054.2"
    assert action.verification is None and not action.failed


def test_verification_updates_the_action_it_checked(sample_state: AnalysisState):
    obs = _act(sample_state, "python_analysis", {"code": "result = None"})
    check = Verifier().verify(sample_state, obs)
    sample_state.record_verification(check.passed, check.reason, check.method)

    [action] = sample_state.completed_actions
    assert action.verification == "FAIL" and action.failed
    assert "None" in action.verification_reason
    assert sample_state.failed_actions() == [action]


def test_error_action_counts_as_failed(sample_state: AnalysisState):
    _act(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    assert [a.status for a in sample_state.failed_actions()] == ["error"]


def test_subtask_history_and_interpretation(sample_state: AnalysisState):
    sample_state.next_step()
    sample_state.set_subtask("inspect the data")
    _act(sample_state, "data_inspection", {"aspect": "overview"})
    sample_state.annotate_last_action("12 rows, blanks in two columns")
    sample_state.annotate_last_action("a second annotation must not overwrite the first")
    sample_state.set_subtask("   ")  # blank is ignored

    assert sample_state.current_subtask == "inspect the data"
    assert [h["subtask"] for h in sample_state.subtask_history] == ["inspect the data"]
    assert sample_state.completed_actions[0].interpretation == "12 rows, blanks in two columns"


def test_findings_are_deduplicated(sample_state: AnalysisState):
    first = sample_state.add_finding("duplicates", "12 rows", count=12)
    again = sample_state.add_finding("duplicates", "12 rows", count=12)
    other = sample_state.add_finding("duplicates", "3 rows", count=3)
    assert first is not None and again is None and other is not None
    assert len(sample_state.findings) == 2


def test_inspection_findings_come_from_structured_output(dirty_df: pd.DataFrame):
    state = AnalysisState(task="t", dataframe=dirty_df)
    obs = _act(state, "data_inspection", {"aspect": "overview"})
    added = update_after_observation(state, obs)

    kinds = {(f.kind, f.column) for f in added}
    assert ("duplicates", None) in kinds
    assert ("non_numeric_text", "sales") in kinds
    assert ("outliers", "sales") in kinds
    assert ("negative_values", "quantity") in kinds
    assert all(f.source == "inspection" and f.step == 1 for f in added)
    assert update_after_observation(state, obs) == []  # nothing new the second time


def test_narrow_inspections_also_produce_findings(dirty_df: pd.DataFrame):
    state = AnalysisState(task="t", dataframe=dirty_df)
    duplicates = update_after_observation(state, _act(state, "data_inspection", {"aspect": "duplicates"}))
    missing = update_after_observation(state, _act(state, "data_inspection", {"aspect": "missing"}))
    assert [f.kind for f in duplicates] == ["duplicates"] and duplicates[0].count == 12
    assert {f.column for f in missing} >= {"region", "sales"}


def test_other_tools_and_errors_add_no_findings(sample_state: AnalysisState):
    ok = _act(sample_state, "python_analysis", {"code": "result = 1"})
    err = _act(sample_state, "data_inspection", {"aspect": "nonsense"})
    assert update_after_observation(sample_state, ok) == []
    assert update_after_observation(sample_state, err) == []


def test_a_data_quality_verification_failure_becomes_a_finding():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 1.0, 5.0]})
    state = AnalysisState(task="t", dataframe=df)
    obs = _act(state, "python_analysis", {"code": "result = float(df['v'].sum())"})
    check = Verifier().verify(state, obs)
    assert not check.passed

    [finding] = update_after_verification(state, check)
    assert finding.kind == "duplicates_affect_result" and finding.source == "verification"
    assert "1 exact duplicate rows" in finding.description

    passed = Verifier().verify(state, _act(state, "python_analysis", {"code": "result = float(df.drop_duplicates()['v'].sum())"}))
    assert update_after_verification(state, passed) == []


def test_verification_status_tracks_open_failures(sample_state: AnalysisState):
    assert sample_state.verification_status() == {
        "last_step_check": "none", "n_step_checks": 0, "open_failures": [], "unable_to_check": 0,
        "rejected_final_answers": 0,
    }
    _act(sample_state, "python_analysis", {"code": "result = 1"})
    sample_state.record_verification(False, "result changes without duplicates", "duplicate_sensitivity")
    status = sample_state.verification_status()
    assert status["last_step_check"] == "FAIL"
    assert status["open_failures"] == [
        {"step": 1, "method": "duplicate_sensitivity", "reason": "result changes without duplicates", "outcome": "failure"}
    ]

    _act(sample_state, "python_analysis", {"code": "result = 2"})
    sample_state.record_verification(True, "ok", "execution_status")
    status = sample_state.verification_status()
    assert status["last_step_check"] == "PASS" and status["open_failures"] == []

    sample_state.record_answer_attempt("wrong", verified=False, accepted=False)
    assert sample_state.verification_status()["rejected_final_answers"] == 1


def test_rendered_state_has_every_section_a_decision_needs(dirty_df: pd.DataFrame):
    state = AnalysisState(task="Total West sales?", dataframe=dirty_df, dataset_info={"n_rows": 235})
    state.current_objective = "compute the West total"
    state.expected_output = "a number"
    state.set_subtask("look at the data first")
    obs = _act(state, "data_inspection", {"aspect": "overview"})
    update_after_observation(state, obs)
    state.annotate_last_action("has duplicates and text in sales")
    _act(state, "python_analysis", {"code": "result = float(pd.to_numeric(df['sales'], errors='coerce').sum())"})
    check = Verifier().verify(state, state.observations[-1])
    state.record_verification(check.passed, check.reason, check.method)

    text = state.summary_for_llm()
    for section in (
        "ORIGINAL TASK: Total West sales?",
        "OBJECTIVE: compute the West total",
        "EXPECTED OUTPUT: a number",
        "CURRENT SUBTASK: look at the data first",
        "DATA-QUALITY FINDINGS",
        "COMPLETED ACTIONS (2)",
        "FAILED OR REJECTED ATTEMPTS",
        "VERIFICATION STATUS: last step check=FAIL",
        "OPEN FAILURES",
    ):
        assert section in text, section
    assert "[step 1] data_inspection(aspect='overview') -> success | verification:" not in text  # unverified: no label yet
    assert "[step 2] python_analysis(code=" in text and "-> success | verification: FAIL" in text
    assert "your interpretation: has duplicates and text in sales" in text
    assert "verification failed because: result changes when 12 exact duplicate rows are removed" in text
    assert "12 rows are exact duplicates" in text  # the finding, not only the raw result


def test_log_dict_exposes_the_evolving_state_and_is_json_serializable(dirty_df: pd.DataFrame):
    state = AnalysisState(task="t", dataframe=dirty_df)
    state.set_subtask("inspect")
    update_after_observation(state, _act(state, "data_inspection", {"aspect": "overview"}))

    log = state.to_log_dict()
    json.dumps(log)
    assert log["current_subtask"] == "inspect"
    assert log["completed_actions"][0]["tool"] == "data_inspection"
    assert any(f["kind"] == "duplicates" for f in log["findings"])
    assert log["verification_status"]["last_step_check"] == "none"
