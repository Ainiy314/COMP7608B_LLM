"""Registry of available semantic tools, used for dynamic tool selection."""

from __future__ import annotations

from tools.base import Tool, ToolSpec
from tools.data_inspection import DataInspectionTool
from tools.python_analysis import PythonAnalysisTool
from tools.sql_analysis import SQLAnalysisTool
from tools.statistical_analysis import StatisticalAnalysisTool
from tools.visualization import VisualizationTool


class ToolRegistry:
    """Name -> Tool lookup, plus the specs handed to the LLM for selection."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or default_tools():
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool {name!r}; available: {sorted(self._tools)}")
        return self._tools[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        """Candidate tool metadata returned to ToolSelector."""
        return [tool.spec() for tool in self._tools.values()]

    def specs_as_dicts(self) -> list[dict]:
        """JSON-serializable specs, for LLM prompts and the API layer."""
        return [spec.to_dict() for spec in self.specs()]


def default_tools() -> list[Tool]:
    return [
        DataInspectionTool(),
        PythonAnalysisTool(),
        SQLAnalysisTool(),
        StatisticalAnalysisTool(),
        VisualizationTool(),
    ]
