"""Tool execution boundary (CLAUDE.md section 8).

``ToolExecutor`` is the single place that actually calls a tool. It
validates arguments, times the call, guards against a tool implementation
raising unexpectedly (tools are supposed to catch their own errors and
return an error ``ToolResult``, but the executor is the safety net if one
doesn't), and folds the result into ``AnalysisState`` as an
``Observation``. ``core.py`` never calls a tool directly.
"""

from __future__ import annotations

import time
from typing import Any

from agent.state import MAX_OBSERVATION_DATA_CHARS, AnalysisState, Observation
from tools.base import ToolResult, ToolStatus, compact_json, truncate
from tools.registry import ToolRegistry


class ToolExecutor:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, state: AnalysisState, tool_name: str, arguments: dict[str, Any]) -> Observation:
        started = time.perf_counter()
        state.last_input_dataframe = state.dataframe
        state.step_inputs[state.step_count] = state.dataframe
        rows_before, columns_before = len(state.dataframe), [str(c) for c in state.dataframe.columns]
        result = self._run_tool(tool_name, state, arguments)
        latency_ms = (time.perf_counter() - started) * 1000
        if result.status is ToolStatus.SUCCESS and result.dataframe is not None:
            state.set_working_dataframe(
                result.dataframe,
                tool_name,
                code=arguments.get("code"),
                rows_before=rows_before,
                columns_before=columns_before,
                in_place=result.dataframe_edited_in_place,
            )
        return state.record_observation(
            tool_name, arguments, result, latency_ms=latency_ms, view=self._view(tool_name, result)
        )

    def _view(self, tool_name: str, result: ToolResult) -> str:
        """The compact text of this result that the LLM will read (stored on
        the observation, so the log shows exactly what the model saw)."""
        if result.status is ToolStatus.ERROR:
            return truncate(f"ERROR: {result.error}", MAX_OBSERVATION_DATA_CHARS)
        if tool_name not in self.registry:
            return compact_json(result.data, MAX_OBSERVATION_DATA_CHARS)
        return self.registry.get(tool_name).describe_result(result.data, MAX_OBSERVATION_DATA_CHARS)

    def _run_tool(self, tool_name: str, state: AnalysisState, arguments: dict[str, Any]) -> ToolResult:
        if tool_name not in self.registry:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                summary=f"unknown tool {tool_name!r}",
                error=f"unknown tool {tool_name!r}; available: {self.registry.names()}",
            )

        tool = self.registry.get(tool_name)
        missing = [a for a in tool.required_arguments if a not in arguments or arguments[a] in (None, "", [])]
        if missing:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                summary=f"missing required arguments {missing}",
                error=f"missing required arguments {missing} for tool {tool_name!r}",
            )

        try:
            return tool.run(state, **arguments)
        except Exception as exc:  # noqa: BLE001 - last-resort safety net; tools should self-guard
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.ERROR,
                summary=f"{tool_name} raised unexpectedly: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
