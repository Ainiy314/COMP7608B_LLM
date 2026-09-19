"""``data/tasks.json``: the task set for data/dirty_sales.csv."""

from __future__ import annotations

import csv
import importlib.util
import statistics
from collections import Counter
from pathlib import Path

import pytest

from evaluation.scoring import score_answer
from evaluation.tasks import CATEGORIES, EvalTask, load_tasks
from tools.visualization import REPO_ROOT

TASKS_PATH = REPO_ROOT / "data" / "tasks.json"


@pytest.fixture(scope="module")
def tasks() -> list[EvalTask]:
    return load_tasks(TASKS_PATH)


@pytest.fixture(scope="module")
def by_id(tasks: list[EvalTask]) -> dict[str, EvalTask]:
    return {t.task_id: t for t in tasks}


def _builder():
    spec = importlib.util.spec_from_file_location("build_tasks", REPO_ROOT / "scripts" / "build_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_file_matches_the_generator_script():
    builder = _builder()
    assert TASKS_PATH.read_text(encoding="utf-8") == builder.render(builder.build_tasks()), (
        "data/tasks.json is stale: run `python scripts/build_tasks.py`"
    )


def test_every_category_is_covered_by_several_tasks(tasks: list[EvalTask]):
    counts = Counter(t.category for t in tasks)
    assert set(counts) == CATEGORIES
    assert all(n >= 3 for n in counts.values()), counts


def test_every_injected_issue_type_is_exercised(tasks: list[EvalTask]):
    conditions = {c for t in tasks for c in t.metadata["data_quality_conditions"]}
    assert {"duplicates", "missing_values", "non_numeric_values", "outliers", "invalid_values"} <= conditions


def test_task_metadata_is_complete(tasks: list[EvalTask]):
    for task in tasks:
        assert task.valid_tools, task.task_id
        for key in ("data_quality_conditions", "expected_result_type", "difficulty", "multi_step", "verification_requirements"):
            assert key in task.metadata, (task.task_id, key)
    assert any(t.metadata["multi_step"] for t in tasks) and any(not t.metadata["multi_step"] for t in tasks)
    assert {t.task_id for t in tasks if t.metadata.get("requires_plot")} == {"T14", "T15", "T16"}
    assert all("visualization" in t.valid_tools for t in tasks if t.metadata.get("requires_plot"))


def _text(value: float) -> str:
    """How a careful answer would print a number."""
    return f"{value:,.2f}" if abs(value) >= 100 else f"{value:.3f}"


def test_scorer_accepts_the_correct_answer_and_rejects_the_naive_one(tasks: list[EvalTask]):
    """A task is only useful if the injected issue changes the answer AND the
    scoring tolerance is tight enough to tell the two apart."""
    checked = 0
    for task in tasks:
        truth = task.ground_truth
        naive = task.metadata.get("naive_answer")
        if truth.type == "number":
            assert score_answer(truth, f"The answer is {_text(truth.value)}.").correct, task.task_id
            assert score_answer(truth, f"The answer is {truth.value:g}.").correct, task.task_id
            if naive is not None:
                assert not score_answer(truth, f"The answer is {naive}.").correct, f"{task.task_id}: naive answer passes"
                assert not score_answer(truth, f"The answer is {_text(float(naive))}.").correct, f"{task.task_id}: rounded naive answer passes"
                checked += 1
        elif truth.type == "contains_all":
            assert score_answer(truth, f"It is {truth.values[0]}.").correct, task.task_id
            assert not score_answer(truth, f"It is {naive}.").correct, f"{task.task_id}: naive answer passes"
            checked += 1
    assert checked >= 12


# ---- independent cross-check: standard library only, no pandas/scipy -------------


@pytest.fixture(scope="module")
def csv_rows() -> list[dict[str, str]]:
    with open(REPO_ROOT / "data" / "dirty_sales.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _distinct(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen, out = set(), []
    for row in rows:
        key = tuple(row.values())
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def _clean_sales(rows: list[dict[str, str]]) -> list[tuple[dict[str, str], float]]:
    """RULES_A: distinct rows, numeric sales, sales <= 10,000."""
    cleaned = []
    for row in _distinct(rows):
        try:
            sales = float(row["sales"])
        except ValueError:  # blank or 'unknown'
            continue
        if sales <= 10_000:
            cleaned.append((row, sales))
    return cleaned


def test_counting_answers_match_an_independent_computation(by_id, csv_rows):
    assert by_id["T01"].ground_truth.value == len(csv_rows) - len(_distinct(csv_rows))
    assert by_id["T05"].ground_truth.value == len(_distinct(csv_rows))
    assert by_id["T02"].ground_truth.value == sum(1 for r in csv_rows if r["region"] == "")
    assert by_id["T03"].ground_truth.value == sum(1 for r in csv_rows if r["sales"] not in ("",) and not _is_number(r["sales"]))
    assert by_id["T04"].ground_truth.value == sum(1 for r in csv_rows if int(r["quantity"]) < 0)
    assert by_id["T14"].ground_truth.value == sum(1 for r in csv_rows if int(r["quantity"]) > 100)
    assert by_id["T16"].ground_truth.value == sum(1 for r in csv_rows if r["customer_rating"] and not 1 <= float(r["customer_rating"]) <= 5)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def test_aggregation_answers_match_an_independent_computation(by_id, csv_rows):
    cleaned = _clean_sales(csv_rows)

    west_total = sum(s for row, s in cleaned if row["region"] == "West")
    assert by_id["T06"].ground_truth.value == pytest.approx(west_total, rel=1e-9)

    mean_all = statistics.fmean(s for _, s in cleaned)
    assert by_id["T19"].ground_truth.value == pytest.approx(mean_all, rel=1e-9)

    per_region: dict[str, list[float]] = {}
    for row, s in cleaned:
        if row["region"]:
            per_region.setdefault(row["region"], []).append(s)
    best = max(per_region, key=lambda region: statistics.fmean(per_region[region]))
    assert by_id["T07"].ground_truth.values == [best]

    distinct = _distinct(csv_rows)
    electronics_pct = 100 * sum(1 for r in distinct if r["department"] == "Electronics") / len(distinct)
    assert by_id["T08"].ground_truth.value == pytest.approx(electronics_pct, abs=1e-4)

    by_month: dict[int, float] = {}
    for row, s in cleaned:
        by_month[int(row["date"][5:7])] = by_month.get(int(row["date"][5:7]), 0.0) + s
    assert by_id["T09"].ground_truth.value == pytest.approx(100 * (by_month[1] - by_month[6]) / by_month[1], abs=1e-4)
    peak = max(by_month, key=by_month.get)
    assert by_id["T15"].ground_truth.values == [["", "January", "February", "March", "April", "May", "June"][peak]]

    positive = [(row, s) for row, s in cleaned if int(row["quantity"]) > 0]
    by_dept: dict[str, float] = {}
    for row, s in positive:
        by_dept[row["department"]] = by_dept.get(row["department"], 0.0) + s
    assert by_id["T18"].ground_truth.value == pytest.approx(max(by_dept.values()), abs=0.01)


def test_the_rules_actually_change_the_answers(by_id):
    """The injected issues must matter: naive and correct answers must differ."""
    for task_id in ("T05", "T06", "T07", "T09", "T15", "T18", "T19"):
        task = by_id[task_id]
        expected = task.ground_truth.value if task.ground_truth.type == "number" else task.ground_truth.values[0]
        assert task.metadata["naive_answer"] != expected, task_id
