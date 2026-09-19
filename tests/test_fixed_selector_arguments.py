"""Baseline 2: fixed tool order, arguments filled by the LLM (DECISION[D1])."""

from __future__ import annotations

import json

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from agent.selector import FixedSequenceSelector
from agent.state import AnalysisState
from tools.registry import ToolRegistry


def _args(**arguments) -> str:
    return json.dumps({"arguments": arguments})


def test_llm_fills_arguments_only_for_tools_that_require_them(sample_state: AnalysisState):
    llm = MockLLM([_args(code="result = df['sales'].sum()")])
    selector = FixedSequenceSelector(["data_inspection", "python_analysis"], llm=llm, registry=ToolRegistry())

    first = selector.select(sample_state)
    assert first.arguments == {} and len(llm.calls) == 0  # data_inspection needs no arguments

    second = selector.select(sample_state)
    assert second.selected_tool == "python_analysis"  # the LLM did not get to choose the tool
    assert second.arguments == {"code": "result = df['sales'].sum()"}
    assert second.reason == "fixed tool-selection policy (arguments filled by LLM)"
    assert len(llm.calls) == 1


def test_argument_filling_retries_then_reports_failure_explicitly(sample_state: AnalysisState):
    llm = MockLLM(["not json", _args(other="x")])
    selector = FixedSequenceSelector(["python_analysis"], llm=llm, registry=ToolRegistry())

    decision = selector.select(sample_state)
    assert decision.arguments == {}
    assert "argument filling failed" in decision.reason
    assert len(llm.calls) == 2


def test_selector_without_llm_passes_no_arguments(sample_state: AnalysisState):
    decision = FixedSequenceSelector(["python_analysis"]).select(sample_state)
    assert decision.arguments == {}
    assert decision.reason == "fixed tool-selection policy"


def test_agent_fixed_mode_runs_a_tool_that_needs_arguments(sample_df: pd.DataFrame):
    responses = [
        _args(code="result = round(df['sales'].sum(), 1)"),  # argument filling
        "Total sales are 2054.2.",  # best-effort answer synthesis (fixed sequence exhausted)
    ]
    agent = Agent(
        llm=MockLLM(responses),
        tools=ToolRegistry(),
        config=AgentConfig(
            tool_selection_mode="fixed",
            fixed_tool_sequence=["python_analysis"],
            task_understanding_enabled=False,
        ),
    )
    state = agent.run("What are total sales?", sample_df)

    assert state.observations[0].status.value == "success"
    assert state.final_answer == "Total sales are 2054.2."


def test_agent_fixed_mode_can_disable_llm_argument_filling(sample_df: pd.DataFrame):
    agent = Agent(
        llm=MockLLM(["Best effort."]),
        tools=ToolRegistry(),
        config=AgentConfig(
            tool_selection_mode="fixed",
            fixed_tool_sequence=["python_analysis"],
            fixed_fill_arguments_with_llm=False,
            task_understanding_enabled=False,
            verification_enabled=False,
        ),
    )
    state = agent.run("task", sample_df)

    assert state.observations[0].status.value == "error"  # no 'code' argument was supplied
    assert "missing required arguments" in state.observations[0].error
