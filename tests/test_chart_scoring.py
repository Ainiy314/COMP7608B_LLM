"""Chart tasks (U20-U27) are scored from the run's visualization calls.

Each task's expected chart is drawn here by the real visualization tool from
data prepared by hand (not by the task generator), so the scorer, the tool and
the generated expectations are checked against each other."""

from __future__ import annotations

import pandas as pd
import pytest

from agent.state import AnalysisState, Observation
from evaluation.scoring import score_answer
from evaluation.tasks import GroundTruth, load_tasks
from tools.visualization import REPO_ROOT, VisualizationTool


@pytest.fixture(scope="module")
def by_id():
    return {t.task_id: t for t in load_tasks(REPO_ROOT / "data" / "benchmark_tasks.json")}


def _draw(frame: pd.DataFrame, tmp_path, step: int = 1, **args) -> Observation:
    result = VisualizationTool(output_dir=str(tmp_path)).run(AnalysisState(task="t", dataframe=frame), **args)
    assert result.ok, result.error
    return Observation(step=step, tool_name="visualization", tool_input=args, status=result.status, summary="", data=result.data, artifacts=result.artifacts)


def _read(task) -> pd.DataFrame:
    return pd.read_csv(task.dataset_path())


def _numeric(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _correct_chart(task_id: str, frame: pd.DataFrame, tmp_path) -> Observation:
    if task_id == "U20":
        clean = frame.drop_duplicates()
        clean = clean[clean.cnt <= 10000]
        hourly = clean.groupby("hr", as_index=False).cnt.mean().rename(columns={"cnt": "mean_cnt"})
        return _draw(hourly, tmp_path, kind="line", x="hr", y="mean_cnt")
    if task_id == "U21":
        return _draw(frame, tmp_path, kind="box", x="cnt", group_by="season")
    if task_id == "U22":
        clean = _numeric(frame.drop_duplicates(), "alcohol")
        return _draw(clean[clean.alcohol.between(0, 25)], tmp_path, kind="scatter", x="alcohol", y="quality")
    if task_id == "U23":
        clean = _numeric(frame.drop_duplicates(), "alcohol")
        return _draw(clean[clean.alcohol.between(0, 25)], tmp_path, kind="box", x="alcohol", group_by="wine_type")
    if task_id == "U24":
        clean = _numeric(frame.drop_duplicates(), "G3", "studytime")
        clean = clean[clean.G3.between(0, 20) & clean.studytime.between(1, 4)]
        return _draw(clean, tmp_path, kind="box", x="G3", group_by="studytime")
    if task_id == "U25":
        clean = _numeric(frame.drop_duplicates(), "G3", "absences")
        return _draw(clean[clean.G3.between(0, 20)], tmp_path, kind="scatter", x="absences", y="G3")
    if task_id == "U26":
        clean = frame.drop_duplicates().assign(subscribed=lambda f: (f.y == "yes") * 100.0)
        return _draw(clean, tmp_path, kind="bar", x="subscribed", group_by="job")
    return _draw(frame, tmp_path, kind="histogram", x="age")


CONCLUSIONS = {"U20": "FINAL_ANSWER: the peak hour is 17", "U27": "FINAL_ANSWER: 30-39"}


@pytest.mark.parametrize("task_id", [f"U{i}" for i in range(20, 28)])
def test_the_expected_chart_from_correctly_prepared_data_scores_correct(by_id, tmp_path, task_id):
    task = by_id[task_id]
    observation = _correct_chart(task_id, _read(task), tmp_path)
    score = score_answer(task.ground_truth, CONCLUSIONS.get(task_id, "FINAL_ANSWER: chart drawn"), [observation])
    assert score.correct, score.detail


def test_a_scatter_of_uncleaned_data_is_wrong(by_id, tmp_path):
    task = by_id["U22"]
    raw = _numeric(_read(task), "alcohol")  # duplicates and alcohol=100 kept
    score = score_answer(task.ground_truth, "FINAL_ANSWER: done", [_draw(raw, tmp_path, kind="scatter", x="alcohol", y="quality")])
    assert score.correct is False and "points instead of" in score.detail


def test_wrong_kind_swapped_axes_and_no_chart_are_wrong(by_id, tmp_path):
    task = by_id["U21"]
    frame = _read(task)
    swapped = _draw(frame, tmp_path, kind="box", x="season", group_by="cnt")
    histogram = _draw(frame, tmp_path, step=2, kind="histogram", x="cnt")
    assert score_answer(task.ground_truth, "FINAL_ANSWER: x", [swapped, histogram]).correct is False
    assert score_answer(task.ground_truth, "FINAL_ANSWER: x", []).detail == "no chart was drawn"


def test_a_failed_chart_step_does_not_count(by_id, tmp_path):
    task = by_id["U21"]
    observation = _correct_chart("U21", _read(task), tmp_path)
    observation.status = observation.status.__class__("error")
    assert score_answer(task.ground_truth, "FINAL_ANSWER: x", [observation]).correct is False


def test_the_conclusion_is_required_when_the_task_asks_for_one(by_id, tmp_path):
    task = by_id["U27"]
    observation = _correct_chart("U27", _read(task), tmp_path)
    score = score_answer(task.ground_truth, "FINAL_ANSWER: 40-49", [observation])
    assert score.correct is False and score.accuracy == 0.5


def test_without_a_run_record_a_chart_task_is_not_judged():
    truth = GroundTruth(type="chart", chart={"kind": "line", "x": "a"})
    assert score_answer(truth, "FINAL_ANSWER: x").correct is None


def test_a_bar_or_box_with_groups_on_x_and_values_on_y_is_the_same_chart(by_id, tmp_path):
    bank = by_id["U26"]
    clean = _read(bank).drop_duplicates().assign(rate=lambda f: (f.y == "yes") * 100.0)
    bar = _draw(clean, tmp_path, kind="bar", x="job", y="rate")
    assert score_answer(bank.ground_truth, "FINAL_ANSWER: done", [bar]).correct
    bike = by_id["U21"]
    box = _draw(_read(bike), tmp_path, kind="box", x="season", y="cnt")
    assert score_answer(bike.ground_truth, "FINAL_ANSWER: done", [box]).correct
