"""Final answers are verified; a rejected answer sends the agent back to tool selection."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from tools.registry import ToolRegistry


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps: list[int] | None = None) -> str:
    return json.dumps({"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "ready"})


def _agent(responses: list[str], **config) -> tuple[Agent, MockLLM]:
    config.setdefault("task_understanding_enabled", False)
    llm = MockLLM(responses)
    return Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig(**config)), llm


def test_ungrounded_answer_is_rejected_then_recovered(sample_df: pd.DataFrame):
    responses = [
        _call("python_analysis", code="result = df['sales'].sum()"),
        _answer("Total sales are 9,999.", [1]),  # invented number -> rejected
        _call("python_analysis", code="result = round(df['sales'].sum(), 1)"),
        _answer("Total sales are 2054.2.", [3]),
    ]
    agent, _ = _agent(responses)
    state = agent.run("What are total sales?", sample_df)

    assert [a.verified for a in state.answer_attempts] == [False, True]
    assert [a.accepted for a in state.answer_attempts] == [False, True]
    assert state.final_answer == "Total sales are 2054.2."
    assert state.revisions[0].action == "recompute_unsupported_values"
    assert any("final-answer verification" in f for f in state.failures)
    # The rejected answer was visible to the next selection decision.
    assert any(e.event_type.value == "REVISION_STARTED" for e in state.events)


def test_answer_without_any_tool_run_is_rejected(sample_df: pd.DataFrame):
    responses = [
        _answer("The dataset has plenty of rows."),
        _call("data_inspection", aspect="overview"),
        _answer("The dataset has 12 rows."),
    ]
    agent, _ = _agent(responses)
    state = agent.run("How many rows?", sample_df)

    assert state.answer_attempts[0].verified is False
    assert state.revisions[0].action == "gather_supporting_evidence"
    assert state.final_answer == "The dataset has 12 rows."
    assert len(state.observations) == 1


def test_rejected_answer_is_accepted_when_revision_is_disabled(sample_df: pd.DataFrame):
    responses = [_call("data_inspection", aspect="overview"), _answer("Total sales are 9,999.")]
    agent, _ = _agent(responses, revision_enabled=False)
    state = agent.run("What are total sales?", sample_df)

    assert state.final_answer == "Total sales are 9,999."
    assert [a.verified for a in state.answer_attempts] == [False]
    assert any("revision disabled" in q for q in state.unresolved_questions)
    assert state.revisions == []


def test_answer_is_accepted_after_revision_budget_is_exhausted(sample_df: pd.DataFrame):
    responses = [_call("data_inspection", aspect="overview"), _answer("Total sales are 9,999.")]
    agent, _ = _agent(responses, max_revisions=1, max_steps=6)
    state = agent.run("What are total sales?", sample_df)

    # The first rejection uses the only allowed revision; the repeated answer fails again
    # but is returned anyway (bounded loop), and stays marked as having failed verification.
    assert state.final_answer == "Total sales are 9,999."
    assert [a.accepted for a in state.answer_attempts] == [False, True]
    assert [a.verified for a in state.answer_attempts] == [False, False]
    # The refused retry is recorded, but it does not count: the budget was already used up.
    assert (state.revision_count, state.check_revisions) == (1, 1)
    assert [r.should_retry for r in state.revisions] == [True, False]
    assert state.revisions[-1].action == "give_up"
    assert [a.outcome for a in state.answer_attempts] == ["failure", "failure"]


def test_verification_disabled_records_unverified_attempt(sample_df: pd.DataFrame):
    agent, _ = _agent([_answer("Total sales are 9,999.")], verification_enabled=False)
    state = agent.run("What are total sales?", sample_df)

    assert state.final_answer == "Total sales are 9,999."
    assert [a.verified for a in state.answer_attempts] == [None]
    assert state.verifications == []


def test_disabling_a_check_lets_the_answer_through(sample_df: pd.DataFrame):
    responses = [_call("data_inspection", aspect="overview"), _answer("Total sales are 9,999.")]
    # 9,999 was returned by no step. Two checks object to that: grounding (no step returned it)
    # and provenance (the answer names no source). With both off the answer goes through.
    agent, _ = _agent(responses, disabled_verification_checks=["answer_grounding", "answer_provenance"])
    state = agent.run("What are total sales?", sample_df)

    assert [a.verified for a in state.answer_attempts] == [True]

    agent, _ = _agent(responses, disabled_verification_checks=["answer_grounding"])
    state = agent.run("What are total sales?", sample_df)
    assert [(a.outcome, a.verified) for a in state.answer_attempts] == [("unable_to_check", None)]


def test_llm_usage_is_attributed_to_the_run(sample_df: pd.DataFrame):
    responses = [_call("data_inspection", aspect="overview"), _answer("The dataset has 12 rows.")]
    agent, llm = _agent(responses)
    state = agent.run("How many rows?", sample_df)

    assert state.llm_usage["calls"] == 2
    assert state.cost()["llm"]["calls"] == 2
    assert state.cost()["tool_calls"] == 1
    assert llm.usage.calls == 2


def test_fixed_mode_requires_a_tool_sequence():
    with pytest.raises(ValueError, match="fixed_tool_sequence"):
        Agent(llm=MockLLM(["x"]), tools=ToolRegistry(), config=AgentConfig(tool_selection_mode="fixed"))
