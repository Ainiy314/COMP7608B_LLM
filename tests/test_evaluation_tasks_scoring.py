from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.scoring import score_answer
from evaluation.tasks import GroundTruth, TaskFormatError, load_tasks


def _task(**overrides) -> dict:
    task = {
        "task_id": "T01",
        "category": "aggregation",
        "question": "What are total sales?",
        "dataset": "data/sample.csv",
        "ground_truth": {"type": "number", "value": 2054.2, "rel_tol": 0.001},
        "valid_tools": ["python_analysis"],
        "metadata": {"difficulty": "easy"},
    }
    task.update(overrides)
    return task


def _write(tmp_path: Path, tasks: list) -> Path:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    return path


def test_load_tasks_parses_valid_file(tmp_path: Path):
    [task] = load_tasks(_write(tmp_path, [_task()]))
    assert task.task_id == "T01"
    assert task.ground_truth.type == "number"
    assert task.ground_truth.value == 2054.2
    assert task.valid_tools == ["python_analysis"]
    assert task.dataset_path().is_file()


@pytest.mark.parametrize(
    "override, message",
    [
        ({"category": "nonsense"}, "category"),
        ({"question": " "}, "question"),
        ({"valid_tools": ["pandas_groupby"]}, "valid_tools"),
        ({"ground_truth": {"type": "number"}}, "value"),
        ({"ground_truth": {"type": "contains_all", "values": []}}, "values"),
        ({"ground_truth": {"type": "bogus"}}, "ground_truth.type"),
        ({"dataset": "data/does_not_exist.csv"}, "dataset file not found"),
    ],
)
def test_load_tasks_rejects_invalid_tasks(tmp_path: Path, override: dict, message: str):
    with pytest.raises(TaskFormatError, match=message):
        load_tasks(_write(tmp_path, [_task(**override)]))


def test_the_tools_a_task_may_list_are_exactly_the_registered_tools(tmp_path: Path):
    from evaluation.tasks import TOOL_NAMES
    from tools.registry import ToolRegistry

    registered = ToolRegistry().names()
    assert set(TOOL_NAMES) == set(registered)
    assert "sql_analysis" in TOOL_NAMES

    # Every registered tool can be listed; listing one is the task author's choice, never automatic.
    for name in registered:
        [task] = load_tasks(_write(tmp_path, [_task(valid_tools=[name])]))
        assert task.valid_tools == [name]


def test_the_shipped_task_files_still_list_the_tools_they_listed_before():
    """Accepting ``sql_analysis`` as a name adds it to no task: which tasks SQL
    is a valid choice for has not been decided."""
    for path in ("data/tasks.json", "data/dsbench/tasks.json"):
        tasks = load_tasks(path)
        assert all("sql_analysis" not in task.valid_tools for task in tasks), path


def test_load_tasks_rejects_duplicate_ids_and_empty_files(tmp_path: Path):
    with pytest.raises(TaskFormatError, match="duplicate task_id"):
        load_tasks(_write(tmp_path, [_task(), _task()]))
    with pytest.raises(TaskFormatError, match="non-empty"):
        load_tasks(_write(tmp_path, []))
    with pytest.raises(TaskFormatError, match="not found"):
        load_tasks(tmp_path / "missing.json")


def test_number_scoring_within_tolerance_and_rounding():
    truth = GroundTruth(type="number", value=93936.9, rel_tol=0.0001)
    assert score_answer(truth, "West total is 93,937.").correct  # rounding
    assert score_answer(truth, "It is about 93,936.9 units").correct
    wrong = score_answer(truth, "Total is 90,000")
    assert wrong.correct is False
    assert 0.9 < wrong.accuracy < 1.0  # graded, not all-or-nothing


def test_number_scoring_no_number_is_wrong():
    result = score_answer(GroundTruth(type="number", value=5.0), "There are five rows.")
    assert result.correct is False
    assert result.accuracy == 0.0


def test_number_scoring_percent_matches_fraction_truth():
    assert score_answer(GroundTruth(type="number", value=0.125), "Growth was 12.5%").correct


def test_contains_all_scoring_is_case_insensitive_and_graded():
    truth = GroundTruth(type="contains_all", values=["West", "South"])
    assert score_answer(truth, "The top regions are west and SOUTH.").correct
    partial = score_answer(truth, "Only West stands out.")
    assert partial.correct is False
    assert partial.accuracy == 0.5


def test_manual_ground_truth_is_not_auto_judged():
    result = score_answer(GroundTruth(type="manual", description="plot shows an upward trend"), "See plot.")
    assert result.correct is None
    assert result.accuracy is None
