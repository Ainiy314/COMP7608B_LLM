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
