"""The formal benchmark: rule-incomplete tasks, leak-free questions, tool labels."""

from __future__ import annotations

import pytest

from evaluation.scoring import score_answer
from evaluation.tasks import EvalTask, load_tasks
from tools.visualization import REPO_ROOT

INCOMPLETE = {"U03", "U10", "U11", "U13", "U14", "U16", "U28", "U29"}


@pytest.fixture(scope="module")
def by_id() -> dict[str, EvalTask]:
    return {t.task_id: t for t in load_tasks(REPO_ROOT / "data" / "benchmark_tasks.json")}


def test_exactly_the_planned_tasks_leave_their_rules_unstated(by_id):
    assert {i for i, t in by_id.items() if t.metadata.get("rule_type") == "incomplete"} == INCOMPLETE


@pytest.mark.parametrize("task_id", sorted(INCOMPLETE))
def test_a_rule_incomplete_question_does_not_state_its_rules(by_id, task_id):
    question = by_id[task_id].question.lower()
    assert "evaluation copy" not in question
    assert "remove" not in question and "exclude" not in question


@pytest.mark.parametrize("task_id", sorted(INCOMPLETE))
def test_acceptable_readings_score_and_unacceptable_ones_do_not(by_id, task_id):
    task = by_id[task_id]
    for reading in task.metadata["readings"]["acceptable"]:
        assert score_answer(task.ground_truth, f"FINAL_ANSWER: {reading['value']}").correct is True, reading
    for reading in task.metadata["readings"]["unacceptable"]:
        assert score_answer(task.ground_truth, f"FINAL_ANSWER: {reading['value']}").correct is False, reading


@pytest.mark.parametrize("task_id", ["U02", "U04", "U06"])
def test_counting_questions_do_not_give_the_count_away(by_id, task_id):
    question = by_id[task_id].question.lower()
    assert " one " not in question and "g3=25" not in question


def test_sql_is_labelled_on_tasks_it_suits_and_not_on_text_parsing(by_id):
    labelled = {i for i, t in by_id.items() if "sql_analysis" in t.valid_tools}
    assert {"U01", "U03", "U11", "U29", "D01", "D09"} <= labelled
    assert not labelled & {"D06", "D07", "D08"}


def test_categories_stay_balanced(by_id):
    categories = [t.category for t in by_id.values()]
    assert len(categories) == 40
    assert {categories.count(c) for c in set(categories)} == {8}
