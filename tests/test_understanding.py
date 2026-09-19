from __future__ import annotations

import json

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from agent.understanding import TaskUnderstander
from tools.registry import ToolRegistry


def _understanding_json(**overrides) -> str:
    payload = {
        "objective": "Compute total sales per city",
        "expected_output": "a table of city -> total",
        "candidate_operations": ["group aggregation"],
        "ambiguities": ["are duplicate rows expected?"],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_understander_parses_structured_response():
    understanding = TaskUnderstander(MockLLM([_understanding_json()])).understand("total sales by city?", {})
    assert understanding.objective == "Compute total sales per city"
    assert understanding.candidate_operations == ["group aggregation"]
    assert understanding.ambiguities == ["are duplicate rows expected?"]
    assert not understanding.fallback


def test_understander_retries_then_succeeds():
    llm = MockLLM(["not json", _understanding_json()])
    understanding = TaskUnderstander(llm).understand("task", {})
    assert not understanding.fallback
    assert len(llm.calls) == 2


def test_understander_falls_back_explicitly_on_unusable_output():
    understanding = TaskUnderstander(MockLLM(["not json"])).understand("the raw task", {})
    assert understanding.fallback
    assert understanding.objective == "the raw task"
    assert understanding.fallback_reason


def test_understander_rejects_missing_objective():
    understanding = TaskUnderstander(MockLLM([_understanding_json(objective="  ")])).understand("the raw task", {})
    assert understanding.fallback


def test_agent_records_understanding_in_state_and_event(sample_df: pd.DataFrame):
    responses = [
        _understanding_json(),
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "look"}),
        json.dumps({"action": "final_answer", "final_answer": "done", "reason": "done"}),
    ]
    llm = MockLLM(responses)
    agent = Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig())
    state = agent.run("total sales by city?", sample_df)

    assert state.current_objective == "Compute total sales per city"
    assert state.expected_output == "a table of city -> total"
    assert "are duplicate rows expected?" in state.unresolved_questions
    event = next(e for e in state.events if e.event_type.value == "TASK_UNDERSTOOD")
    assert event.metadata["llm_used"] is True
    assert event.metadata["fallback"] is False

    # The selector's prompt is built from the understood state.
    selection_prompt = llm.calls[1][1]
    assert "Compute total sales per city" in selection_prompt
    assert "hints, not a plan" in selection_prompt


def test_agent_can_disable_task_understanding(sample_df: pd.DataFrame):
    responses = [json.dumps({"action": "final_answer", "final_answer": "done", "reason": "d"})]
    llm = MockLLM(responses)
    agent = Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig(task_understanding_enabled=False, verification_enabled=False))
    state = agent.run("raw task", sample_df)

    assert state.current_objective == "raw task"
    assert len(llm.calls) == 1
