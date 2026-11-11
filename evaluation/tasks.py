"""Evaluation task schema (CLAUDE.md section 3 of the requirement: a task is
Dataset + User Question + Ground Truth + Task Metadata, never just a CSV).

``data/tasks.json`` is a JSON object ``{"tasks": [ ... ]}``; each task:

.. code-block:: json

    {
      "task_id": "T01",
      "category": "data_exploration",
      "question": "How many exact duplicate rows does the dataset contain?",
      "dataset": "data/dirty_sales.csv",
      "ground_truth": {"type": "number", "value": 15, "abs_tol": 0},
      "valid_tools": ["data_inspection", "python_analysis"],
      "metadata": {
        "data_quality_conditions": ["duplicates"],
        "expected_result_type": "number",
        "difficulty": "easy",
        "multi_step": false,
        "verification_requirements": "duplicates must be counted before any aggregation"
      }
    }

Ground-truth types (DECISION[D6] -- how answers are judged):

* ``number``: correct if the judged text states a number within
  ``max(abs_tol, rel_tol * |value|)`` of ``value`` (plus rounding). Optional:
  ``alternatives`` (other acceptable values, for a task with several legitimate
  readings) and ``accept_below`` (any value in [0, accept_below] is correct, for
  p-values too small to state exactly).
* ``categorical``: correct if any label in ``values`` appears as whole words.
* ``contains_all``: correct if the answer mentions every string in ``values``
  (case-insensitive) -- for rankings, group names, yes/no keywords.
* ``chart``: judged from the run's successful ``visualization`` calls, not from
  the answer text. ``chart`` gives the expected call (``kind`` and the columns
  ``x``, ``y``, ``group_by`` in the tool's own terms; a column matches when the
  expected name is part of the actual one, so ``mean_cnt`` matches ``cnt``).
  ``expect`` checks the plotted data (``n`` points, ``n_groups``, ``y_max``
  within 0.5%), which shows whether the stated cleaning happened. When
  ``values`` is given, the answer must also state one of those labels (the
  conclusion the chart should support).
* ``manual``: cannot be checked automatically; excluded from success/accuracy
  and counted separately for human review.

``required_capabilities`` (optional) lists what a run must actually do on the
task (see ``evaluation/tool_evidence.py``), for example produce a chart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools.registry import default_tools
from tools.visualization import REPO_ROOT

CATEGORIES = {"data_exploration", "aggregation", "statistical_analysis", "visualization", "multi_step"}
GROUND_TRUTH_TYPES = {"number", "contains_all", "categorical", "chart", "manual"}
CAPABILITIES = {"chart", "statistical_test"}
CHART_FIELDS = {"kind", "x", "y", "group_by"}
CHART_EXPECTATIONS = {"n", "n_groups", "y_max"}
TOOL_NAMES = frozenset(tool.name for tool in default_tools())
"""The names a task may list in ``valid_tools``: exactly the registered tools,
read from the registry so the two cannot drift apart. Which of them a given
task lists is the task author's decision, not derived from this set."""


class TaskFormatError(ValueError):
    """The task file does not follow the schema."""


@dataclass
class GroundTruth:
    type: str
    value: float | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    values: list[str] = field(default_factory=list)
    description: str = ""
    alternatives: list[float] = field(default_factory=list)
    accept_below: float | None = None
    chart: dict[str, str] = field(default_factory=dict)
    """``chart`` type: the expected visualization call."""
    expect: dict[str, float] = field(default_factory=dict)
    """``chart`` type: checks on the data the chart was drawn from."""


@dataclass
class EvalTask:
    task_id: str
    category: str
    question: str
    dataset: str
    """Path relative to the repository root."""
    ground_truth: GroundTruth
    valid_tools: list[str] = field(default_factory=list)
    """Tools that can validly solve the task (several may). Used to judge tool
    selection without assuming a single correct tool."""
    metadata: dict[str, Any] = field(default_factory=dict)
    required_capabilities: list[str] = field(default_factory=list)
    """What a run must actually do on this task, judged from its record."""

    def dataset_path(self, root: Path = REPO_ROOT) -> Path:
        return root / self.dataset


def load_tasks(path: str | Path, root: Path = REPO_ROOT, check_datasets: bool = True) -> list[EvalTask]:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TaskFormatError(f"task file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise TaskFormatError(f"task file is not valid JSON: {exc}") from exc

    entries = raw.get("tasks") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise TaskFormatError("task file must be an object with a non-empty 'tasks' list")

    tasks = [_parse_task(entry, index) for index, entry in enumerate(entries)]
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise TaskFormatError(f"duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)
        if check_datasets and not task.dataset_path(root).is_file():
            raise TaskFormatError(f"{task.task_id}: dataset file not found: {task.dataset}")
    return tasks


def _parse_task(entry: Any, index: int) -> EvalTask:
    if not isinstance(entry, dict):
        raise TaskFormatError(f"task #{index} is not an object")
    task_id = entry.get("task_id")
    label = task_id if isinstance(task_id, str) and task_id else f"task #{index}"

    for key in ("task_id", "category", "question", "dataset"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            raise TaskFormatError(f"{label}: '{key}' must be a non-empty string")
    if entry["category"] not in CATEGORIES:
        raise TaskFormatError(f"{label}: category {entry['category']!r} not in {sorted(CATEGORIES)}")

    valid_tools = entry.get("valid_tools", [])
    if not isinstance(valid_tools, list) or not set(valid_tools) <= TOOL_NAMES:
        raise TaskFormatError(f"{label}: valid_tools must be a subset of {sorted(TOOL_NAMES)}")
    required = entry.get("required_capabilities", [])
    if not isinstance(required, list) or not set(required) <= CAPABILITIES:
        raise TaskFormatError(f"{label}: required_capabilities must be a subset of {sorted(CAPABILITIES)}")

    return EvalTask(
        task_id=entry["task_id"],
        category=entry["category"],
        question=entry["question"],
        dataset=entry["dataset"],
        ground_truth=_parse_ground_truth(entry.get("ground_truth"), label),
        valid_tools=list(valid_tools),
        metadata=dict(entry.get("metadata") or {}),
        required_capabilities=list(required),
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_ground_truth(raw: Any, label: str) -> GroundTruth:
    if not isinstance(raw, dict) or raw.get("type") not in GROUND_TRUTH_TYPES:
        raise TaskFormatError(f"{label}: ground_truth.type must be one of {sorted(GROUND_TRUTH_TYPES)}")
    kind = raw["type"]
    if kind == "number":
        value = raw.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TaskFormatError(f"{label}: ground_truth.value must be a number")
        alternatives = raw.get("alternatives", [])
        accept_below = raw.get("accept_below")
        if not isinstance(alternatives, list) or not all(_is_number(v) for v in alternatives):
            raise TaskFormatError(f"{label}: ground_truth.alternatives must be a list of numbers")
        if accept_below is not None and not _is_number(accept_below):
            raise TaskFormatError(f"{label}: ground_truth.accept_below must be a number")
        return GroundTruth(
            type=kind,
            value=float(value),
            abs_tol=float(raw.get("abs_tol", 0.0)),
            rel_tol=float(raw.get("rel_tol", 0.0)),
            alternatives=[float(v) for v in alternatives],
            accept_below=None if accept_below is None else float(accept_below),
        )
    if kind in ("contains_all", "categorical"):
        values = raw.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
            raise TaskFormatError(f"{label}: ground_truth.values must be a non-empty list of strings")
        return GroundTruth(type=kind, values=list(values))
    if kind == "chart":
        chart, expect, values = raw.get("chart"), raw.get("expect", {}), raw.get("values", [])
        if not isinstance(chart, dict) or not isinstance(chart.get("kind"), str):
            raise TaskFormatError(f"{label}: ground_truth.chart must be an object with a 'kind'")
        if set(chart) - CHART_FIELDS or not all(isinstance(v, str) and v for v in chart.values()):
            raise TaskFormatError(f"{label}: ground_truth.chart takes non-empty strings for {sorted(CHART_FIELDS)}")
        if not isinstance(expect, dict) or set(expect) - CHART_EXPECTATIONS or not all(_is_number(v) for v in expect.values()):
            raise TaskFormatError(f"{label}: ground_truth.expect takes numbers for {sorted(CHART_EXPECTATIONS)}")
        if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
            raise TaskFormatError(f"{label}: ground_truth.values must be a list of strings")
        return GroundTruth(
            type=kind,
            chart=dict(chart),
            expect={k: float(v) for k, v in expect.items()},
            values=list(values),
            description=str(raw.get("description", "")),
        )
    return GroundTruth(type=kind, description=str(raw.get("description", "")))
