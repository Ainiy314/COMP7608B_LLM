from __future__ import annotations

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from tools.registry import ToolRegistry


def test_executor_executes_selected_tool_and_records_observation(sample_state: AnalysisState):
    executor = ToolExecutor(ToolRegistry())
    obs = executor.execute(sample_state, "data_inspection", {"aspect": "overview"})

    assert obs.tool_name == "data_inspection"
    assert obs.status.value == "success"
    assert obs.latency_ms is not None and obs.latency_ms >= 0
    assert sample_state.last_observation is obs


def test_executor_reports_unknown_tool_as_error_observation(sample_state: AnalysisState):
    executor = ToolExecutor(ToolRegistry())
    obs = executor.execute(sample_state, "not_a_tool", {})

    assert obs.status.value == "error"
    assert "unknown tool" in obs.error


def test_executor_rejects_missing_required_arguments(sample_state: AnalysisState):
    executor = ToolExecutor(ToolRegistry())
    obs = executor.execute(sample_state, "python_analysis", {})

    assert obs.status.value == "error"
    assert "missing required arguments" in obs.error


def test_executor_catches_unexpected_tool_exception(sample_state: AnalysisState, monkeypatch):
    registry = ToolRegistry()
    tool = registry.get("data_inspection")

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(tool, "run", _boom)
    executor = ToolExecutor(registry)
    obs = executor.execute(sample_state, "data_inspection", {"aspect": "overview"})

    assert obs.status.value == "error"
    assert "boom" in obs.error
