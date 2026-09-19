"""The LLM must be able to read what tools computed (not only a one-line summary)."""

from __future__ import annotations

import json

import pandas as pd

from agent.executor import ToolExecutor
from agent.state import MAX_OBSERVATION_DATA_CHARS, AnalysisState
from tools.registry import ToolRegistry


def _execute(state: AnalysisState, tool: str, arguments: dict):
    state.next_step()
    return ToolExecutor(ToolRegistry()).execute(state, tool, arguments)


def test_summary_for_llm_includes_computed_values(sample_state: AnalysisState):
    _execute(sample_state, "python_analysis", {"code": "result = df.groupby('city')['sales'].sum()"})
    summary = sample_state.summary_for_llm()
    # The tool's one-line summary only says "result type=Series"; the values must be visible too.
    assert "Chicago" in summary
    assert "761.9" in summary


def test_summary_for_llm_includes_all_actions_not_just_recent(sample_state: AnalysisState):
    for _ in range(5):
        _execute(sample_state, "data_inspection", {"aspect": "duplicates"})
    summary = sample_state.summary_for_llm()
    assert summary.count("] data_inspection(") == 5


def test_summary_for_llm_keeps_large_results_compact():
    big = pd.DataFrame({"x": range(2000), "y": range(2000)})
    state = AnalysisState(task="t", dataframe=big)
    _execute(state, "python_analysis", {"code": "result = df"})
    summary = state.summary_for_llm()

    assert "1995 more rows not shown" in summary  # a preview, not the frame
    assert len(summary) < 2000
    assert "1999" not in summary  # the last rows never reached the prompt


def test_view_is_stored_on_the_observation_and_shown_verbatim(sample_state: AnalysisState):
    obs = _execute(sample_state, "python_analysis", {"code": "result = round(df['sales'].sum(), 2)"})
    assert "2054.2" in obs.view
    assert obs.view.splitlines()[0] in sample_state.summary_for_llm()
    assert sample_state.to_log_dict()["observations"][0]["view"] == obs.view  # the log shows what the model saw


def test_error_results_are_visible_with_their_message(sample_state: AnalysisState):
    _execute(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    assert "ERROR: ZeroDivisionError" in sample_state.summary_for_llm()


def test_views_never_exceed_the_budget(sample_state: AnalysisState):
    for aspect in ("overview", "describe", "quality"):
        obs = _execute(sample_state, "data_inspection", {"aspect": aspect})
        assert len(obs.view) <= MAX_OBSERVATION_DATA_CHARS


def test_intermediate_results_are_recorded_for_successful_steps_only(sample_state: AnalysisState):
    _execute(sample_state, "data_inspection", {"aspect": "duplicates"})
    _execute(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    assert list(sample_state.intermediate_results) == ["step_1_data_inspection"]
    assert sample_state.intermediate_results["step_1_data_inspection"]["n_rows"] == 12


def test_summary_shows_rejected_final_answer(sample_state: AnalysisState):
    sample_state.next_step()
    sample_state.record_answer_attempt("sales were 9999", verified=False, verification_reason="ungrounded", accepted=False)
    assert "sales were 9999" in sample_state.summary_for_llm()


def test_log_dict_carries_attempts_and_cost_and_is_json_serializable(sample_state: AnalysisState):
    _execute(sample_state, "data_inspection", {"aspect": "overview"})
    sample_state.record_answer_attempt("done", verified=True, verification_reason="ok")
    sample_state.llm_usage = {"calls": 3, "prompt_tokens": 10, "completion_tokens": 5, "latency_ms": 1.5}

    log = sample_state.to_log_dict()
    json.dumps(log)
    assert log["answer_attempts"][0]["answer"] == "done"
    assert log["cost"]["tool_calls"] == 1
    assert log["cost"]["llm"]["calls"] == 3
