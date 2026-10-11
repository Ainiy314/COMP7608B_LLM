from __future__ import annotations

import json

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from tools.registry import ToolRegistry


def _agent(responses: list[str], **config_kwargs) -> tuple[Agent, MockLLM]:
    # Task understanding costs one extra scripted LLM response; tests of the
    # tool loop opt out of it (it is covered in tests/test_understanding.py).
    config_kwargs.setdefault("task_understanding_enabled", False)
    llm = MockLLM(responses=responses)
    agent = Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig(**config_kwargs))
    return agent, llm


def test_dynamic_loop_reaches_final_answer(sample_df: pd.DataFrame):
    responses = [
        json.dumps(
            {
                "action": "call_tool",
                "tool": "data_inspection",
                "arguments": {"aspect": "overview"},
                "reason": "understand data first",
                "relevance": 0.9,
                "expected_reliability": 0.98,
                "estimated_cost": 0.1,
                "confidence": 0.8,
            }
        ),
        json.dumps({"action": "final_answer", "final_answer": "the dataset has 12 rows", "source_steps": [1], "reason": "enough info gathered"}),
    ]
    agent, _ = _agent(responses)
    state = agent.run("How many rows are in the dataset?", sample_df)

    assert state.final_answer == "the dataset has 12 rows"
    assert len(state.observations) == 1
    assert state.observations[0].tool_name == "data_inspection"
    assert state.tool_selections[0].selected_tool == "data_inspection"
    assert state.tool_selections[0].relevance == 0.9
    # One verification of the tool step, one of the candidate final answer.
    assert [v.scope for v in state.verifications] == ["step", "final"]
    assert all(v.passed for v in state.verifications)
    assert [a.verified for a in state.answer_attempts] == [True]
    event_types = [e.event_type.value for e in state.events]
    assert "TASK_STARTED" in event_types
    assert "TOOL_SELECTED" in event_types
    assert "FINAL_RESULT" in event_types


def test_verification_failure_triggers_revision_then_reselection(sample_df: pd.DataFrame):
    responses = [
        json.dumps({"action": "call_tool", "tool": "python_analysis", "arguments": {"code": "result = 1 / 0"}, "reason": "compute something"}),
        json.dumps({"action": "call_tool", "tool": "python_analysis", "arguments": {"code": "result = df['sales'].mean()"}, "reason": "fix the divide-by-zero bug"}),
        json.dumps({"action": "final_answer", "final_answer": "mean sales computed", "reason": "recovered"}),
    ]
    agent, llm = _agent(responses)
    state = agent.run("What is average sales?", sample_df)

    assert len(state.observations) == 2
    assert state.observations[0].status.value == "error"
    assert state.observations[1].status.value == "success"
    assert state.revision_count == 1
    assert state.revisions[0].should_retry is True
    # The redone step passes its check. The answer states no number and names no source step,
    # so where it comes from cannot be determined: it is returned, but not as a pass.
    assert state.verifications[-2].passed
    assert state.verifications[-1].outcome == "unable_to_check"
    assert state.answer_attempts[-1].provenance["status"] == "undetermined"
    assert state.final_answer == "mean sales computed"
    # Revision itself made no LLM call -- only the 3 selector/finalize calls did.
    assert len(llm.calls) == 3


def test_verification_disabled_skips_verifier(sample_df: pd.DataFrame):
    responses = [
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "look"}),
        json.dumps({"action": "final_answer", "final_answer": "done", "reason": "done"}),
    ]
    agent, _ = _agent(responses, verification_enabled=False)
    state = agent.run("task", sample_df)

    assert state.verifications == []
    assert len(state.observations) == 1


def test_fixed_tool_selection_mode_bypasses_llm_choice(sample_df: pd.DataFrame):
    responses = ["Best-effort summary based on the fixed-sequence observations."]
    agent, _ = _agent(
        responses,
        tool_selection_mode="fixed",
        fixed_tool_sequence=["data_inspection"],
        max_steps=5,
    )
    state = agent.run("task", sample_df)

    assert state.tool_selections[0].selected_tool == "data_inspection"
    assert state.tool_selections[0].reason == "fixed tool-selection policy"
    assert state.final_answer == "Best-effort summary based on the fixed-sequence observations."


def test_max_steps_terminates_loop_without_final_answer(sample_df: pd.DataFrame):
    responses = [
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "loop forever"}),
    ]
    agent, _ = _agent(responses, max_steps=2)
    state = agent.run("task", sample_df)

    assert state.step_count == 2
    assert any("max_steps" in q for q in state.unresolved_questions)
    assert state.final_answer is not None


def test_invalid_llm_selection_falls_back_safely(sample_df: pd.DataFrame):
    responses = [
        "not json at all",
        "still not json",
        json.dumps({"action": "final_answer", "final_answer": "recovered after fallback", "reason": "ok"}),
    ]
    agent, _ = _agent(responses)
    state = agent.run("task", sample_df)

    # First selector.select() call exhausts its own 2 internal retries and
    # falls back to data_inspection; the agent never crashes on bad output.
    assert state.tool_selections[0].selected_tool == "data_inspection"
    assert "guardrail fallback" in state.tool_selections[0].reason
    assert state.final_answer == "recovered after fallback"
