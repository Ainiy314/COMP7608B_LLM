"""Evaluation framework v3: final-line scoring, capabilities, strategy events,
task-level uncertainty, robustness and resuming a run."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from agent.llm import MockLLM
from agent.state import Observation
from evaluation.metrics import (
    RunRecord,
    capability_coverage,
    paired_comparisons,
    robustness,
    strategy_adaptation,
    summarize,
)
from evaluation.runner import ExperimentConfig, SystemSpec, run_experiment
from evaluation.scoring import BASIS_FINAL_LINE, BASIS_WHOLE_ANSWER, final_statement, score_answer
from evaluation.tasks import EvalTask, GroundTruth, TaskFormatError, _parse_task
from evaluation.tool_evidence import capabilities_demonstrated, strategy_events
from evaluation.uncertainty import bootstrap_ci, paired_difference, task_ci
from tools.base import ToolStatus


def _number(value=100.0, **kw) -> GroundTruth:
    return GroundTruth(type="number", value=value, rel_tol=0.01, **kw)


def _run(task="T", system="s", correct=True, repeat=0, **kw) -> RunRecord:
    attempts = [] if correct == "none" else [{"answer": "a", "correct": correct, "accepted": True, "accuracy": None}]
    return RunRecord(task_id=task, category="aggregation", system=system, repeat=repeat, seed=0, valid_tools=[], attempts=attempts, **kw)


def _obs(step, tool, status=ToolStatus.SUCCESS, artifacts=None, code=None) -> Observation:
    return Observation(step=step, tool_name=tool, tool_input={"code": code} if code else {}, status=status, summary="", artifacts=artifacts or [])


# Scoring --------------------------------------------------------------------


def test_a_number_in_the_explanation_does_not_score_when_a_final_line_exists():
    score = score_answer(_number(), "Row count was 100.\nFINAL_ANSWER: 250")
    assert score.correct is False
    assert score.basis == BASIS_FINAL_LINE


def test_the_final_line_is_judged_alone_and_the_last_one_counts():
    answer = "FINAL_ANSWER: 7\nOn reflection:\n**FINAL_ANSWER:** 100"
    assert final_statement(answer) == "100"
    assert score_answer(_number(), answer).correct is True


def test_without_a_final_line_the_fallback_is_lenient_and_labelled():
    score = score_answer(_number(), "Totals: 3, 100 and 7.")
    assert score.correct is True
    assert score.basis == BASIS_WHOLE_ANSWER


def test_an_acceptable_alternative_scores():
    truth = _number(alternatives=[120.0])
    assert score_answer(truth, "FINAL_ANSWER: 120").correct is True
    assert score_answer(truth, "FINAL_ANSWER: 110").correct is False


@pytest.mark.parametrize(("answer", "correct"), [("p < 0.001", True), ("8.2e-24", True), ("0.04", False)])
def test_accept_below_handles_p_values_too_small_to_state(answer, correct):
    truth = GroundTruth(type="number", value=0.0, abs_tol=0.00001, accept_below=0.001)
    assert score_answer(truth, f"FINAL_ANSWER: {answer}").correct is correct


def test_categorical_matches_whole_words_only():
    truth = GroundTruth(type="categorical", values=["red", "rosé"])
    assert score_answer(truth, "FINAL_ANSWER: Red").correct is True
    assert score_answer(truth, "FINAL_ANSWER: credit").correct is False


@pytest.mark.parametrize(
    "bad",
    [
        {"required_capabilities": ["telepathy"]},
        {"ground_truth": {"type": "number", "value": 1, "alternatives": ["x"]}},
        {"ground_truth": {"type": "number", "value": 1, "accept_below": True}},
    ],
)
def test_malformed_task_fields_are_rejected(bad):
    entry = {"task_id": "T", "category": "aggregation", "question": "q", "dataset": "d.csv", "ground_truth": {"type": "number", "value": 1}, **bad}
    with pytest.raises(TaskFormatError):
        _parse_task(entry, 0)


# Evidence -------------------------------------------------------------------


def test_only_a_successful_chart_or_test_counts_as_a_capability():
    assert capabilities_demonstrated([_obs(1, "visualization", ToolStatus.ERROR, artifacts=["a.png"])]) == set()
    assert capabilities_demonstrated([_obs(1, "visualization", artifacts=["a.png"])]) == {"chart"}
    assert capabilities_demonstrated([_obs(1, "statistical_analysis")]) == {"statistical_test"}
    assert capabilities_demonstrated([_obs(1, "python_analysis", code="r = stats.ttest_ind(a, b)")]) == {"statistical_test"}
    assert capabilities_demonstrated([_obs(1, "python_analysis", code="r = df.x.mean()")]) == set()


def test_strategy_events_report_what_followed_a_setback():
    flagged = SimpleNamespace(step=2, scope="step", blocks_answer=True)
    state = SimpleNamespace(
        verifications=[flagged],
        observations=[
            _obs(1, "python_analysis", ToolStatus.ERROR),
            _obs(2, "python_analysis"),
            _obs(3, "sql_analysis"),
        ],
    )
    first, second = strategy_events(state)
    assert (first["kind"], first["switched"], first["next_ok"]) == ("tool_error", False, False)
    assert (second["kind"], second["switched"], second["next_ok"]) == ("check", True, True)


def test_a_last_step_setback_has_no_follow_up():
    state = SimpleNamespace(verifications=[], observations=[_obs(1, "python_analysis", ToolStatus.ERROR)])
    assert strategy_events(state)[0]["switched"] is None


def test_strategy_adaptation_rates_exclude_setbacks_nothing_followed():
    events = [
        {"kind": "tool_error", "switched": True, "next_ok": True},
        {"kind": "tool_error", "switched": False, "next_ok": False},
        {"kind": "tool_error", "switched": None, "next_ok": None},
    ]
    block = strategy_adaptation([_run(strategy_events=events)])["tool_error"]
    assert (block["n_setbacks"], block["n_followed"], block["switch_rate"]) == (3, 2, 0.5)
    assert (block["next_ok_after_switch"], block["next_ok_after_same_tool"]) == (1.0, 0.0)


def test_a_manual_task_without_the_required_chart_counts_as_a_failure():
    skipped = _run(correct=None, required_capabilities=["chart"])
    drawn = _run(task="U", correct=None, required_capabilities=["chart"], capabilities_met=["chart"])
    assert capability_coverage([skipped, drawn])["rate"] == 0.5
    block = summarize([skipped, drawn])["confidence_intervals"]["task_success_with_capabilities"]
    assert (block["mean"], block["n_tasks"]) == (0.0, 1)  # the drawn chart still awaits human review


# Uncertainty ----------------------------------------------------------------


def test_repeats_do_not_shrink_the_interval():
    one = [_run(task=f"T{i}", correct=i % 2 == 0) for i in range(10)]
    many = [_run(task=f"T{i}", correct=i % 2 == 0, repeat=r) for i in range(10) for r in range(30)]
    value = lambda run: float(run.attempts[0]["correct"])  # noqa: E731
    assert task_ci(one, value) == task_ci(many, value)


def test_bootstrap_is_reproducible_and_handles_no_data():
    assert bootstrap_ci([0.0, 1.0, 1.0]) == bootstrap_ci([0.0, 1.0, 1.0])
    assert bootstrap_ci([])["mean"] is None


def test_paired_difference_uses_only_tasks_both_systems_have():
    runs = [_run("A", "base", False), _run("A", "new", True), _run("B", "base", True)]
    result = paired_difference(runs, "base", "new", lambda r: float(r.attempts[0]["correct"]))
    assert (result["mean"], result["n_tasks"]) == (1.0, 1)


def test_planned_comparisons_appear_only_for_systems_that_ran():
    runs = [_run("A", "fixed_no_verification"), _run("A", "dynamic_no_verification")]
    assert list(paired_comparisons(runs)) == ["dynamic_selection"]


def test_robustness_separates_quality_tasks_and_measures_repeat_agreement():
    runs = [
        _run("Q", correct=False, data_quality_conditions=["duplicates"]),
        _run("Q", correct=True, repeat=1, data_quality_conditions=["duplicates"]),
        _run("C", correct=True),
        _run("C", correct=True, repeat=1),
    ]
    result = robustness(runs)
    assert (result["success_with_quality_issues"], result["success_without_quality_issues"], result["gap"]) == (0.5, 1.0, 0.5)
    assert result["repeat_agreement"] == 0.5


# Resume ---------------------------------------------------------------------


def test_resume_skips_finished_runs_and_keeps_them(tmp_path, monkeypatch):
    dataset = tmp_path / "d.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(dataset, index=False)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    task = EvalTask("T", "aggregation", "q", str(dataset), GroundTruth(type="number", value=3.0))
    config = ExperimentConfig(systems=[SystemSpec(name="no_tools", kind="no_tools")], repeats=2)
    records = tmp_path / "records.jsonl"

    first = run_experiment([task], config, MockLLM(["FINAL_ANSWER: 3"]), records_path=records)
    assert len(first) == 2
    lines = records.read_text(encoding="utf-8").splitlines()
    records.write_text(lines[0] + "\n", encoding="utf-8")  # as if stopped after one run

    second = run_experiment([task], config, MockLLM(["FINAL_ANSWER: 3"]), records_path=records, resume=True)
    assert sorted(r.repeat for r in second) == [0, 1]
    assert len(records.read_text(encoding="utf-8").splitlines()) == 2
    assert json.loads(lines[0])["attempts"][0]["score_basis"] == BASIS_FINAL_LINE
