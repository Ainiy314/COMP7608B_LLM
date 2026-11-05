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


def test_source_declarations_reports_how_often_the_model_named_no_source():
    from evaluation.metrics import source_declarations

    def attempt(declared, status, origin="selector"):
        return {"answer": "x", "verified": None, "accepted": True, "correct": True, "origin": origin,
                "source_declared": declared, "source_status": status}

    runs = [
        _run(attempts=[attempt(True, "rejected"), attempt(True, "verified")]),
        _run(attempts=[attempt(False, "undetermined")]),
        _run(attempts=[attempt(True, "verified_incomplete")]),
        _run(attempts=[attempt(False, "not_checked", origin="max_steps")]),  # synthesized: cannot declare, not counted
        _run(attempts=[{"answer": "old", "verified": True, "accepted": True, "correct": True}]),  # no record, not counted
    ]
    result = source_declarations(runs)
    assert (result["n_answers"], result["n_declared"]) == (4, 3)
    assert result["declaration_missing_rate"] == pytest.approx(0.25)
    assert result["source_status_counts"] == {"rejected": 1, "undetermined": 1, "verified": 1, "verified_incomplete": 1}

    assert source_declarations([_run(attempts=[{"answer": "old", "verified": True, "accepted": True, "correct": True}])] ) == {
        "n_answers": 0, "n_declared": 0, "declaration_missing_rate": None, "source_status_counts": {},
    }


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


# ---- metrics version 2: check outcomes and answer alarms -------------------------------------


def _checked(outcome: str, correct: bool | None = True, accepted: bool = True) -> dict:
    """An answer as the runner records it today: the outcome, and the legacy flag derived from it."""
    from agent.state import verified_from_outcome

    return {
        "answer": "a",
        "correct": correct,
        "outcome": outcome,
        "verified": verified_from_outcome(outcome),
        "accepted": accepted,
        "accuracy": None if correct is None else float(correct),
    }


def test_answer_outcomes_counts_the_five_outcomes_over_the_answers_a_check_ran_on():
    from evaluation.metrics import answer_outcomes

    runs = [
        _run([_checked("pass")]),
        _run([_checked("pass")]),
        _run([_checked("pass_disclosed")]),
        _run([_checked("unable_to_check")]),
        _run([_checked("unstable")]),
        _run([_checked("failure")]),
        _run([_checked("unchecked")]),  # no check ran: not in the denominator, and not "unable to check"
        _run([], error="RuntimeError: boom"),  # returned nothing
        _run([_attempt(True, verified=True)]),  # record without an outcome
    ]
    result = answer_outcomes(runs)

    assert result["n_runs"] == 9
    assert result["n_checked"] == 6
    assert result["counts"] == {"failure": 1, "unstable": 1, "unable_to_check": 1, "pass_disclosed": 1, "pass": 2}
    assert result["rates"]["pass"] == pytest.approx(2 / 6)
    assert sum(result["rates"].values()) == pytest.approx(1.0)
    assert result["check_pass_rate"] == pytest.approx(3 / 6)
    assert result["unable_to_check_rate"] == pytest.approx(1 / 6)
    assert result["pass_disclosed_rate"] == pytest.approx(1 / 6)
    assert result["pass_disclosed_share_of_passes"] == pytest.approx(1 / 3)
    assert (result["n_unchecked"], result["n_no_answer"], result["n_legacy_passed"]) == (1, 1, 1)


def test_answer_outcomes_reads_the_returned_answer_not_a_rejected_attempt():
    from evaluation.metrics import answer_outcomes

    runs = [_run([_checked("failure", correct=False, accepted=False), _checked("pass")])]
    result = answer_outcomes(runs)
    assert result["n_checked"] == 1
    assert result["counts"]["pass"] == 1 and result["counts"]["failure"] == 0


def test_answer_outcomes_reports_no_rate_when_no_check_ran():
    from evaluation.metrics import answer_outcomes

    for runs in ([], [_run([_checked("unchecked")]), _run([_checked("unchecked")])]):
        result = answer_outcomes(runs)
        assert result["n_checked"] == 0
        assert result["check_pass_rate"] is None
        assert result["unable_to_check_rate"] is None
        assert result["pass_disclosed_rate"] is None
        assert all(rate is None for rate in result["rates"].values())
    assert result["n_unchecked"] == 2


def test_a_record_without_an_outcome_is_never_counted_as_one_of_the_five():
    from evaluation.metrics import answer_conclusion, answer_outcomes

    assert answer_conclusion({"verified": True}) == "legacy_passed"
    assert answer_conclusion({"verified": False}) == "legacy_flagged"  # failure or unstable today? unknown
    assert answer_conclusion({"verified": None}) == "not_recoverable"
    assert answer_conclusion({}) == "not_recoverable"
    assert answer_conclusion({"outcome": "", "verified": True}) == "legacy_passed"
    assert answer_conclusion({"outcome": "something_else", "verified": True}) == "not_recoverable"
    assert answer_conclusion({"outcome": "unable_to_check", "verified": None}) == "unable_to_check"

    runs = [
        _run([_attempt(True, verified=True)]),
        _run([_attempt(False, verified=False)]),
        _run([_attempt(True, verified=None)]),
        _run([{"answer": "bare"}]),
    ]
    result = answer_outcomes(runs)
    assert result["n_checked"] == 0 and result["check_pass_rate"] is None
    assert (result["n_legacy_passed"], result["n_legacy_flagged"], result["n_not_recoverable"]) == (1, 1, 2)


def test_step_check_outcomes_counts_step_checks_and_keeps_old_two_valued_ones_apart():
    from evaluation.metrics import step_check_outcomes

    new = {
        "verifications": [
            {"scope": "step", "outcome": "pass", "passed": True},
            {"scope": "step", "outcome": "unstable", "passed": False},
            {"scope": "step", "outcome": "unable_to_check", "passed": False},
            {"scope": "step", "outcome": "failure", "passed": False},
            {"scope": "final", "outcome": "failure", "passed": False},  # an answer check: not a step check
        ]
    }
    old = {"verifications": [{"passed": True}, {"scope": "step", "passed": False}, {"scope": "final", "passed": False}]}
    runs = [_run([_checked("pass")], trajectory=new), _run([_attempt(True)], trajectory=old), _run([_attempt(True)])]
    result = step_check_outcomes(runs)

    assert result["n_checked"] == 4
    assert result["counts"] == {"failure": 1, "unstable": 1, "unable_to_check": 1, "pass_disclosed": 0, "pass": 1}
    assert result["check_pass_rate"] == pytest.approx(1 / 4)
    assert result["unable_to_check_rate"] == pytest.approx(1 / 4)
    assert (result["n_legacy_passed"], result["n_legacy_not_passed"]) == (1, 1)
    assert result["n_runs_without_trajectory"] == 1

    empty = step_check_outcomes([])
    assert empty["n_checked"] == 0 and empty["check_pass_rate"] is None


def test_answer_alarms_keeps_failure_unstable_and_unable_to_check_apart():
    from evaluation.metrics import answer_alarms

    runs = [
        _run([_checked("failure", correct=False)]),
        _run([_checked("unstable", correct=False)]),
        _run([_checked("unable_to_check", correct=False)]),  # no alarm, no pass: stays in the denominator
        _run([_checked("pass", correct=False)]),  # missed
        _run([_checked("pass")]),
        _run([_checked("pass_disclosed")]),
        _run([_checked("unstable")]),  # an alarm on a right answer
        _run([_checked("unchecked")]),  # no check ran: in no rate
    ]
    result = answer_alarms(runs)
    wrong, right = result["wrong_answers"], result["right_answers"]

    assert result["definition"] == "v2_outcomes"
    assert (wrong["n_answers"], wrong["n_checked"]) == (4, 4)
    assert wrong["alarm_rate"] == pytest.approx(0.5)
    assert wrong["failure_rate"] == pytest.approx(0.25)
    assert wrong["unstable_rate"] == pytest.approx(0.25)
    assert wrong["unable_to_check_rate"] == pytest.approx(0.25)
    assert wrong["pass_rate"] == pytest.approx(0.25)

    assert (right["n_answers"], right["n_checked"]) == (4, 3)
    assert right["alarm_rate"] == pytest.approx(1 / 3)
    assert right["failure_rate"] == 0
    assert right["pass_rate"] == pytest.approx(2 / 3)
    assert right["conclusions"] == {"unstable": 1, "pass_disclosed": 1, "pass": 1, "unchecked": 1}
    assert result["step_labels_available"] is False


def test_answer_alarms_counts_every_candidate_answer_including_rejected_ones():
    from evaluation.metrics import answer_alarms

    runs = [_run([_checked("failure", correct=False, accepted=False), _checked("pass")])]
    result = answer_alarms(runs)
    assert result["wrong_answers"]["alarm_rate"] == 1.0
    assert result["right_answers"]["alarm_rate"] == 0


def test_answer_alarms_puts_an_answer_without_a_label_in_no_rate():
    from evaluation.metrics import answer_alarms

    runs = [_run([_checked("failure", correct=None)]), _run([_checked("pass", correct=None)])]
    result = answer_alarms(runs)
    assert result["unlabelled"] == {"n_answers": 2, "conclusions": {"failure": 1, "pass": 1}}
    for label in ("wrong_answers", "right_answers"):
        assert result[label]["n_answers"] == 0 and result[label]["n_checked"] == 0
        assert result[label]["alarm_rate"] is None and result[label]["pass_rate"] is None

    assert answer_alarms([])["wrong_answers"]["alarm_rate"] is None


def test_old_records_keep_their_v1_numbers_and_enter_no_v2_rate():
    """A record with only ``verified`` cannot say failure from unstable, so it
    is listed, not rated, by v2; the v1 block still reproduces the old numbers."""
    runs = [
        _run([_attempt(False, verified=False)]),
        _run([_attempt(True, verified=False)]),
        _run([_attempt(True, verified=True)]),
        _run([_attempt(False, verified=None)]),
    ]
    summary = summarize(runs)

    v1 = summary["verification"]
    assert v1["definition"] == "v1_verified_flag"
    assert v1["detection_rate"] == 1.0 and v1["false_alarm_rate"] == 0.5

    v2 = summary["answer_alarms"]
    assert v2["wrong_answers"]["conclusions"] == {"legacy_flagged": 1, "not_recoverable": 1}
    assert v2["right_answers"]["conclusions"] == {"legacy_passed": 1, "legacy_flagged": 1}
    assert v2["wrong_answers"]["n_checked"] == 0 and v2["wrong_answers"]["alarm_rate"] is None
    assert v2["right_answers"]["n_checked"] == 0 and v2["right_answers"]["alarm_rate"] is None
    assert summary["metrics_version"] == 3


def test_the_runner_records_what_the_new_metrics_read(tmp_path):
    """End to end with a scripted model: the outcome the agent reached is what the metrics count."""
    import json

    from agent.llm import MockLLM
    from evaluation.runner import ExperimentConfig, SystemSpec, run_experiment
    from evaluation.tasks import load_tasks

    path = tmp_path / "tasks.json"
    task = {
        "task_id": "T01",
        "category": "data_exploration",
        "question": "How many rows does the dataset have?",
        "dataset": "data/sample.csv",
        "ground_truth": {"type": "number", "value": 12},
    }
    path.write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    responses = [
        "The table has 12 rows.",  # no_tools
        json.dumps({"objective": "count rows", "expected_output": "a number", "candidate_operations": [], "ambiguities": []}),
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "count"}),
        json.dumps({"action": "final_answer", "final_answer": "The dataset has 12 rows.", "source_steps": [1], "reason": "done"}),
    ]
    config = ExperimentConfig(systems=[SystemSpec("no_tools", kind="no_tools"), SystemSpec("full_system")])
    records = run_experiment(load_tasks(path), config, MockLLM(responses))
    by_system = summarize_by(records)

    assert by_system["no_tools"]["answer_outcomes"]["n_unchecked"] == 1
    assert by_system["no_tools"]["answer_outcomes"]["check_pass_rate"] is None
    full = by_system["full_system"]
    assert full["answer_outcomes"]["counts"]["pass"] == 1 and full["answer_outcomes"]["check_pass_rate"] == 1.0
    assert full["step_check_outcomes"]["counts"]["pass"] == 1
    assert full["answer_alarms"]["right_answers"]["pass_rate"] == 1.0
