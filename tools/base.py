"""Tool abstraction shared by all semantic analysis tools.

CLAUDE.md section 5 requires that the LLM choose between a handful of
*semantic* tools (inspect data, run a computation, run a statistical test,
make a plot) rather than between individual pandas/numpy/scipy/matplotlib
calls. This module defines the common contract every concrete tool
implements so that the agent can select, execute, and observe them
uniformly regardless of what library actually does the work.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from agent.state import AnalysisState


def format_number(value: Any) -> str:
    """Compact but faithful text for a number: floats keep 10 significant
    digits, enough that a total such as 1234567.891 is not rounded away
    (the LLM quotes what it sees, and answers are checked against tool
    output)."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def truncate(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters, with a marker saying so."""
    if len(text) <= limit:
        return text
    return f"{text[:max(limit - 30, 0)]}... [truncated, {len(text)} chars]"


def compact_json(value: Any, limit: int) -> str:
    """JSON text of ``value`` cut to ``limit`` characters; the default
    rendering of a tool result that has no tool-specific one."""
    return truncate(json.dumps(value, default=str, ensure_ascii=False), limit)


class ToolStatus(str, Enum):
    """Explicit execution outcome (CLAUDE.md section 8: failures must not
    be silently ignored)."""

    SUCCESS = "success"
    ERROR = "error"


@dataclass
class ToolResult:
    """Structured output of a single tool execution.

    This is the raw result a :class:`Tool` returns. The agent converts it
    into an ``Observation`` (see ``agent.state``) before folding it into
    the ``AnalysisState``.
    """

    tool_name: str
    status: ToolStatus
    summary: str
    """Short, human/LLM-readable description of what happened."""

    data: dict[str, Any] = field(default_factory=dict)
    """Structured, machine-checkable payload (numbers, tables-as-dicts,
    test statistics, ...) used for verification and downstream reasoning."""

    artifacts: list[str] = field(default_factory=list)
    """Paths to files produced by the tool (e.g. saved plots)."""

    error: str | None = None

    dataframe: "pd.DataFrame | None" = None
    dataframe_edited_in_place: bool = False
    """With ``dataframe``: the tool changed the frame it was handed instead of
    assigning a new one. Recorded in the working-dataset change log."""
    """The shared working dataset this tool produced, when it replaced it
    (see ``AnalysisState.set_working_dataframe``). ``None`` = unchanged."""

    @property
    def ok(self) -> bool:
        return self.status is ToolStatus.SUCCESS


@dataclass
class ToolSpec:
    """Interpretable, static metadata describing a tool for dynamic
    selection (CLAUDE.md section 7 decision factors) and for the
    frontend/API. Costs and reliabilities are hand-set priors, not
    learned or measured at runtime -- deliberately simple (see CLAUDE.md
    section 18: no learned scoring model yet).
    """

    name: str
    description: str
    capabilities: list[str] = field(default_factory=list)
    input_schema: dict[str, Any] = field(default_factory=dict)
    required_arguments: list[str] = field(default_factory=list)
    output_description: str = ""
    estimated_cost: float = 0.3
    """Rough relative execution cost in [0, 1]; 0 = trivial, 1 = expensive."""
    expected_reliability: float = 0.9
    """Prior belief in [0, 1] that a well-formed call to this tool succeeds
    and produces a sound result, based on the nature of the tool (e.g.
    arbitrary code execution is inherently less reliable than a fixed
    statistical test)."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Tool(ABC):
    """Base class for the four semantic analysis tools.

    Subclasses implement ``run`` and describe their own parameter surface
    via ``input_schema`` (and the metadata below) so a :class:`ToolSpec`
    can be handed to the LLM for dynamic tool selection.
    """

    name: str
    description: str
    """One paragraph, semantic-level description of what this tool is for.
    Written for an LLM deciding whether this tool is relevant to the
    current analysis state -- not a description of the underlying library.
    """

    capabilities: list[str] = []
    """Short capability tags (e.g. 'aggregation', 'correlation_analysis')."""

    required_arguments: list[str] = []
    """Argument names that must be present (and non-empty) for a call to
    even be attempted; used by ToolSelector/ToolExecutor guardrails."""

    output_description: str = ""

    estimated_cost: float = 0.3
    expected_reliability: float = 0.9

    @abstractmethod
    def run(self, state: "AnalysisState", **kwargs: Any) -> ToolResult:
        """Execute the tool against the current analysis state.

        Implementations must never raise for expected failure modes
        (bad column name, non-numeric data, etc.) -- they should catch
        those and return a ``ToolResult`` with ``status=ToolStatus.ERROR``
        instead, so failures are represented explicitly in the trajectory.
        """

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """JSON-schema-like description of accepted keyword arguments."""

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        """Compact text of a successful result for the LLM's next decision.

        The LLM must be able to read what the tool actually computed, but a
        whole DataFrame or plot must not go into a prompt. Each tool
        overrides this to keep what matters for *its* kind of output; the
        default is truncated JSON. Never longer than ``max_chars``."""
        return compact_json(data, max_chars)

    def spec(self) -> ToolSpec:
        """Semantic description of this tool for LLM-driven selection."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            capabilities=list(self.capabilities),
            input_schema=self.input_schema,
            required_arguments=list(self.required_arguments),
            output_description=self.output_description,
            estimated_cost=self.estimated_cost,
            expected_reliability=self.expected_reliability,
        )

    def _error(self, message: str) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status=ToolStatus.ERROR,
            summary=f"{self.name} failed: {message}",
            error=message,
        )
