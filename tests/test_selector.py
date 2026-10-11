from __future__ import annotations

import json

import pandas as pd

from agent.llm import MockLLM
from agent.selector import FixedSequenceSelector, ToolSelector
from agent.state import AnalysisState
from tools.registry import ToolRegistry


def _selector(responses: list[str]) -> tuple[ToolSelector, MockLLM]:
    llm = MockLLM(responses=responses)
    return ToolSelector(llm, ToolRegistry()), llm


def test_selector_selects_a_valid_tool(sample_state: AnalysisState):
    selector, _ = _selector(
        [json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {}, "reason": "look first"})]
    )
    decision = selector.select(sample_state)
    assert decision.action == "call_tool"
    assert decision.selected_tool == "data_inspection"
    assert decision.reason == "look first"


def test_selector_rejects_unknown_tool_and_falls_back(sample_state: AnalysisState):
    selector, _ = _selector(
        [json.dumps({"action": "call_tool", "tool": "not_a_real_tool", "arguments": {}, "reason": "..."})] * 2
    )
    decision = selector.select(sample_state)
    assert decision.selected_tool == "data_inspection"
    assert "guardrail fallback" in decision.reason


def test_selector_accepts_sql_analysis_like_any_registered_tool(sample_state: AnalysisState):
    call = {"action": "call_tool", "tool": "sql_analysis", "arguments": {"query": "SELECT COUNT(*) FROM data"}, "reason": "count"}
    selector, _ = _selector([json.dumps(call)])
    decision = selector.select(sample_state)
    assert (decision.selected_tool, decision.arguments) == ("sql_analysis", {"query": "SELECT COUNT(*) FROM data"})

    missing_query = {"action": "call_tool", "tool": "sql_analysis", "arguments": {}, "reason": "count"}
    selector, _ = _selector([json.dumps(missing_query)] * 2)
    assert "guardrail fallback" in selector.select(sample_state).reason


def _record(state: AnalysisState, code: str, outcome: str) -> None:
    from agent.executor import ToolExecutor

    state.next_step()
    ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": code})
    state.record_verification(passed=False, reason="r", method="m", outcome=outcome)


def test_a_call_that_failed_its_check_may_not_be_repeated_unchanged(sample_state: AnalysisState):
    _record(sample_state, "result = None", "failure")
    repeat = {"action": "call_tool", "tool": "python_analysis", "arguments": {"code": "result = None"}, "reason": "again"}
    selector, _ = _selector([json.dumps(repeat)] * 2)
    assert "guardrail fallback" in selector.select(sample_state).reason


def test_an_unstable_or_unchecked_call_is_not_treated_as_a_failed_one(sample_state: AnalysisState):
    # Only a failure blocks an identical call: e.g. repeating an unstable call with
    # keep_duplicates is a different call, and nothing forbids the same one either.
    for outcome in ("unstable", "unable_to_check"):
        state = AnalysisState(task="t", dataframe=sample_state.dataframe)
        _record(state, "result = 1", outcome)
        repeat = {"action": "call_tool", "tool": "python_analysis", "arguments": {"code": "result = 1"}, "reason": "again"}
        selector, _ = _selector([json.dumps(repeat)])
        assert selector.select(state).selected_tool == "python_analysis"


def test_selector_rejects_call_tool_missing_required_arguments(sample_state: AnalysisState):
    selector, _ = _selector(
        [json.dumps({"action": "call_tool", "tool": "python_analysis", "arguments": {}, "reason": "..."})] * 2
    )
    decision = selector.select(sample_state)
    # python_analysis requires 'code'; missing it triggers the guardrail fallback.
    assert decision.selected_tool == "data_inspection"
    assert "guardrail fallback" in decision.reason


def test_selector_receives_analysis_state(sample_state: AnalysisState):
    sample_state.task = "unique-task-marker-xyz"
    selector, llm = _selector(
        [json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {}, "reason": "..."})]
    )
    selector.select(sample_state)
    system, user = llm.calls[-1]
    assert "unique-task-marker-xyz" in user


def test_selector_prompt_includes_previous_failures(sample_state: AnalysisState):
    sample_state.next_step()
    sample_state.failures.append("step 1 (python_analysis): ZeroDivisionError")
    selector, llm = _selector(
        [json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {}, "reason": "..."})]
    )
    selector.select(sample_state)
    _, user = llm.calls[-1]
    assert "ZeroDivisionError" in user


def test_fixed_sequence_selector_replays_sequence_then_finalizes(sample_state: AnalysisState):
    selector = FixedSequenceSelector(["data_inspection", "statistical_analysis"])
    first = selector.select(sample_state)
    second = selector.select(sample_state)
    third = selector.select(sample_state)

    assert first.selected_tool == "data_inspection"
    assert second.selected_tool == "statistical_analysis"
    assert third.action == "final_answer"
