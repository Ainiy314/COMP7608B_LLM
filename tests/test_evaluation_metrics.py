from __future__ import annotations

import pytest

from evaluation.metrics import RunRecord, summarize, summarize_by


def _attempt(correct: bool | None, verified: bool | None = None, accepted: bool = True, accuracy: float | None = None) -> dict:
    return {
        "answer": "a",
        "correct": correct,
        "verified": verified,
        "accepted": accepted,
        "accuracy": accuracy if accuracy is not None else (None if correct is None else float(correct)),
    }


def _run(attempts: list[dict], system: str = "s", tools: list[str] | None = None, valid: list[str] | None = None, **kw) -> RunRecord:
    return RunRecord(
        task_id="T",
        category="aggregation",
        system=system,
        repeat=0,
        seed=0,
        valid_tools=valid or [],
        attempts=attempts,
        selected_tools=tools or [],
        **kw,
    )


def test_success_rate_and_accuracy_use_final_accepted_answer():
    runs = [
        _run([_attempt(True)]),
        _run([_attempt(False, verified=False, accepted=False), _attempt(True, verified=True)]),
        _run([_attempt(False)]),
        _run([_attempt(False)]),
    ]
    summary = summarize(runs)
    assert summary["task_success_rate"] == 0.5
    assert summary["result_accuracy"] == 0.5


def test_crashed_run_counts_as_failure():
    runs = [_run([_attempt(True)]), _run([], error="RuntimeError: boom")]
    summary = summarize(runs)
    assert summary["task_success_rate"] == 0.5
    assert summary["n_crashed"] == 1


def test_manual_runs_are_excluded_from_success_and_counted_separately():
    runs = [_run([_attempt(True)]), _run([_attempt(None)])]
    summary = summarize(runs)
    assert summary["task_success_rate"] == 1.0
    assert summary["n_needs_manual_review"] == 1


def test_recovery_rate_is_first_wrong_then_final_right():
    runs = [
        _run([_attempt(False, verified=False, accepted=False), _attempt(True, verified=True)]),  # recovered
        _run([_attempt(False, verified=False, accepted=False), _attempt(False, verified=False)]),  # not recovered
        _run([_attempt(True, verified=True)]),  # never wrong: not in the denominator
    ]
    recovery = summarize(runs)["recovery"]
    assert recovery == {"rate": 0.5, "n_first_attempt_wrong": 2, "n_recovered": 1}


def test_recovery_rate_is_none_when_nothing_started_wrong():
    assert summarize([_run([_attempt(True)])])["recovery"]["rate"] is None


def test_verification_effectiveness_reports_detection_and_false_alarms():
    runs = [
        _run([_attempt(False, verified=False), ]),  # wrong, flagged: detected
        _run([_attempt(False, verified=True)]),  # wrong, passed: missed
        _run([_attempt(True, verified=True)]),  # right, passed
        _run([_attempt(True, verified=False)]),  # right, flagged: false alarm
        _run([_attempt(False, verified=None)]),  # not verified: ignored
    ]
    verification = summarize(runs)["verification"]
    assert verification["detection_rate"] == 0.5
    assert verification["false_alarm_rate"] == 0.5
    assert verification["n_wrong_answers"] == 2
    assert verification["n_right_answers"] == 2


def test_tool_selection_uses_valid_tool_sets_not_a_single_answer():
    runs = [
        _run([_attempt(True)], tools=["data_inspection", "python_analysis", "visualization"], valid=["data_inspection", "python_analysis"]),
        _run([_attempt(True)], tools=["statistical_analysis"], valid=[]),  # no valid_tools annotated: excluded
    ]
    selection = summarize(runs)["tool_selection"]
    assert selection["n_selections"] == 3
    assert selection["rate"] == pytest.approx(2 / 3)


def test_efficiency_includes_cost_per_correct_answer():
    cost = {"steps": 4, "tool_calls": 2, "tool_latency_ms": 10.0, "llm": {"calls": 3, "prompt_tokens": 100, "completion_tokens": 20, "latency_ms": 90.0}}
    runs = [_run([_attempt(True)], cost=cost), _run([_attempt(False)], cost=cost)]
    efficiency = summarize(runs)["efficiency"]
    assert efficiency["mean_steps"] == 4
    assert efficiency["mean_tool_calls"] == 2
    assert efficiency["mean_tokens"] == 120
    assert efficiency["mean_latency_ms"] == 100
    assert efficiency["tokens_per_correct_answer"] == 240  # both runs' tokens paid for one correct answer
    assert efficiency["tool_calls_per_correct_answer"] == 4


def test_summarize_by_groups_runs():
    runs = [_run([_attempt(True)], system="a"), _run([_attempt(False)], system="b")]
    by_system = summarize_by(runs)
    assert by_system["a"]["task_success_rate"] == 1.0
    assert by_system["b"]["task_success_rate"] == 0.0
    by_category = summarize_by(runs, key=lambda r: r.category)
    assert by_category["aggregation"]["n_runs"] == 2
