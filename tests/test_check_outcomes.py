"""Check outcomes, retry budgets and rollback (RELIABILITY.md sections 5 and 11).

A check ends in one of five outcomes. Only ``failure`` means there is
executable evidence that something is wrong; ``unstable`` and
``unable_to_check`` are different things and are handled differently.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.answer_checks import AnswerProvenanceCheck
from agent.core import Agent, AgentConfig
from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.revision import Reviser
from agent.state import (
    OUTCOME_FAILURE,
    OUTCOME_PASS,
    OUTCOME_PASS_DISCLOSED,
    OUTCOME_UNABLE,
    OUTCOME_UNSTABLE,
    AnalysisState,
    VerificationResult,
    verified_from_outcome,
    worst_outcome,
)
from agent.trajectory import build_trajectory, final_answer_summary
from agent.verifier import (
    CrossCheckStrategy,
    DuplicateSensitivityStrategy,
    NumericConstraintStrategy,
    RecomputationStrategy,
    SuspiciousOutputStrategy,
    Verifier,
    _combine,
)
from tools.base import ToolResult, ToolStatus
from tools.registry import ToolRegistry


def _state(df: pd.DataFrame) -> AnalysisState:
    state = AnalysisState(task="t", dataframe=df, dataset_info={"n_rows": len(df)})
    state.next_step()
    return state


def _pairs() -> pd.DataFrame:
    return pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 6.0], "b": [2.0, 4.1, 5.9, 8.2, 11.0]})


def _with_duplicates() -> pd.DataFrame:
    return pd.DataFrame({"region": ["West", "East", "West"], "sales": [10.0, 5.0, 10.0]})


def _recorded(state: AnalysisState, tool: str, data: dict) -> object:
    result = ToolResult(tool_name=tool, status=ToolStatus.SUCCESS, summary="ok", data=data)
    return state.record_observation(tool, {}, result)


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps: list[int] | None = None) -> str:
    return json.dumps({"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "ready"})


def _agent(responses: list[str], **config) -> Agent:
    config.setdefault("task_understanding_enabled", False)
    return Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=AgentConfig(**config))


# ---- the outcome model ----------------------------------------------------------------------------


def test_an_outcome_decides_the_legacy_passed_flag_never_the_other_way_round():
    assert VerificationResult(passed=True, reason="", method="m").outcome == OUTCOME_PASS
    assert VerificationResult(passed=False, reason="", method="m").outcome == OUTCOME_FAILURE
    # A contradictory pair is resolved in favour of the outcome.
    unstable = VerificationResult(passed=True, reason="", method="m", outcome=OUTCOME_UNSTABLE)
    assert (unstable.passed, unstable.status, unstable.blocks_answer) == (False, "UNSTABLE", True)
    unable = VerificationResult(passed=True, reason="", method="m", outcome=OUTCOME_UNABLE)
    assert (unable.passed, unable.status, unable.blocks_answer) == (False, "UNABLE_TO_CHECK", False)
    disclosed = VerificationResult(passed=False, reason="", method="m", outcome=OUTCOME_PASS_DISCLOSED)
    assert (disclosed.passed, disclosed.status, disclosed.blocks_answer) == (True, "PASS_DISCLOSED", False)
    with pytest.raises(ValueError):
        VerificationResult(passed=True, reason="", method="m", outcome="looks fine")


def test_outcomes_merge_to_the_worst_one():
    order = [OUTCOME_PASS, OUTCOME_PASS_DISCLOSED, OUTCOME_UNABLE, OUTCOME_UNSTABLE, OUTCOME_FAILURE]
    for index, outcome in enumerate(order):
        assert worst_outcome(order[: index + 1]) == outcome
    assert worst_outcome([]) == OUTCOME_PASS


def test_the_legacy_verified_flag_follows_the_outcome():
    assert verified_from_outcome(OUTCOME_PASS) is True
    assert verified_from_outcome(OUTCOME_PASS_DISCLOSED) is True
    assert verified_from_outcome(OUTCOME_UNSTABLE) is False
    assert verified_from_outcome(OUTCOME_FAILURE) is False
    assert verified_from_outcome(OUTCOME_UNABLE) is None
    assert verified_from_outcome("unchecked") is None


def test_combining_checks_keeps_every_reason_not_only_the_first():
    combined = _combine(
        [
            VerificationResult(passed=True, reason="ran", method="execution_status"),
            VerificationResult(passed=False, reason="could not compare", method="cross_check", outcome=OUTCOME_UNABLE),
            VerificationResult(passed=False, reason="depends on duplicates", method="duplicate_sensitivity", outcome=OUTCOME_UNSTABLE),
            VerificationResult(passed=False, reason="result is empty", method="suspicious_output"),
        ],
        empty_reason="none",
    )
    assert combined.outcome == OUTCOME_FAILURE
    assert combined.method == "suspicious_output"  # the worst problem names the result
    for reason in ("result is empty", "depends on duplicates", "could not compare"):
        assert reason in combined.reason
    assert [(i["method"], i["outcome"]) for i in combined.issues] == [
        ("suspicious_output", OUTCOME_FAILURE),
        ("duplicate_sensitivity", OUTCOME_UNSTABLE),
        ("cross_check", OUTCOME_UNABLE),
    ]
    assert combined.evidence["failed_checks"] == ["suspicious_output"]


def test_a_disclosed_sensitivity_is_a_pass_that_stays_visible():
    combined = _combine(
        [
            VerificationResult(passed=True, reason="ran", method="execution_status"),
            VerificationResult(passed=True, reason="duplicates kept on purpose", method="duplicate_sensitivity", outcome=OUTCOME_PASS_DISCLOSED),
        ],
        empty_reason="none",
    )
    assert combined.outcome == OUTCOME_PASS_DISCLOSED and combined.passed is True
    assert "duplicates kept on purpose" in combined.reason
    assert [i["method"] for i in combined.issues] == ["duplicate_sensitivity"]


# ---- S2 numeric constraint (registry Q12) ---------------------------------------------------------


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_numeric_constraint_fails_a_top_level_number_that_is_not_finite(value: float):
    state = _state(_pairs())
    observation = _recorded(state, "statistical_analysis", {"statistic": value, "p_value": 0.5})
    result = NumericConstraintStrategy().check(state, observation)
    assert result.outcome == OUTCOME_FAILURE
    assert "statistic is not finite" in result.reason


def test_numeric_constraint_does_not_look_inside_nested_values():
    state = _state(_pairs())
    observation = _recorded(state, "python_analysis", {"kind": "dict", "value": {"r": 3.0}})
    assert NumericConstraintStrategy().check(state, observation).outcome == OUTCOME_PASS


# ---- S3 recomputation (registry Q12) --------------------------------------------------------------


def _statistic(state: AnalysisState, **arguments):
    return ToolExecutor(ToolRegistry()).execute(state, "statistical_analysis", arguments)


def test_recomputation_fails_a_reported_correlation_that_differs():
    state = _state(_pairs())
    observation = _statistic(state, test="pearsonr", columns=["a", "b"])
    observation.data["r"] = observation.data["r"] - 0.2
    result = RecomputationStrategy().check(state, observation)
    assert result.outcome == OUTCOME_FAILURE
    assert "mismatch" in result.reason


def test_recomputation_checks_the_mean_of_a_confidence_interval():
    state = _state(_pairs())
    observation = _statistic(state, test="describe_ci", columns=["a"], confidence=0.95)
    assert RecomputationStrategy().check(state, observation).outcome == OUTCOME_PASS
    observation.data["mean"] = observation.data["mean"] + 1.0
    assert RecomputationStrategy().check(state, observation).outcome == OUTCOME_FAILURE


def test_recomputation_that_cannot_run_is_unable_to_check_not_a_failure():
    state = _state(_pairs())
    observation = _statistic(state, test="pearsonr", columns=["a", "b"])
    observation.tool_input["columns"] = ["a", "no_such_column"]
    result = RecomputationStrategy().check(state, observation)
    assert result.outcome == OUTCOME_UNABLE
    assert "recomputation raised" in result.reason


# ---- S4 suspicious output -------------------------------------------------------------------------


def test_a_snippet_that_only_cleans_and_returns_none_is_not_a_failed_result():
    state = _state(pd.DataFrame({"sales": [1.0, None, 3.0]}))
    observation = ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": "df = df.dropna()\nresult = None"})
    result = SuspiciousOutputStrategy().check(state, observation)
    assert result.outcome == OUTCOME_UNABLE
    assert "changed the working dataset" in result.reason


def test_none_from_a_snippet_that_changed_nothing_is_still_a_failure():
    state = _state(pd.DataFrame({"sales": [1.0, None, 3.0]}))
    observation = ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": "result = None"})
    assert SuspiciousOutputStrategy().check(state, observation).outcome == OUTCOME_FAILURE


def test_a_nan_or_empty_result_fails_even_when_the_snippet_also_changed_the_data():
    for code in ("df = df.dropna()\nresult = float('nan')", "df = df.dropna()\nresult = df[df['sales'] < 0]"):
        state = _state(pd.DataFrame({"sales": [1.0, None, 3.0]}))
        observation = ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": code})
        assert SuspiciousOutputStrategy().check(state, observation).outcome == OUTCOME_FAILURE


# ---- S5 duplicate sensitivity ---------------------------------------------------------------------


def _python(state: AnalysisState, code: str, **extra):
    return ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": code, **extra})


def test_a_result_that_depends_on_duplicate_rows_is_unstable_not_failed():
    state = _state(_with_duplicates())
    result = DuplicateSensitivityStrategy().check(state, _python(state, "result = df['sales'].sum()"))
    assert result.outcome == OUTCOME_UNSTABLE
    assert result.evidence["absolute_difference"] == 10.0
    assert result.evidence["relative_difference"] == pytest.approx(0.4)


def test_keeping_duplicates_on_purpose_is_a_disclosed_pass_with_both_values():
    state = _state(_with_duplicates())
    result = DuplicateSensitivityStrategy().check(state, _python(state, "result = df['sales'].sum()", keep_duplicates=True))
    assert result.outcome == OUTCOME_PASS_DISCLOSED
    assert (result.evidence["original"], result.evidence["without_duplicates"]) == ("25.0", "15.0")


def test_a_rerun_that_errors_is_unable_to_check_not_a_pass():
    state = _state(_with_duplicates())
    # 3 rows -> fine; 2 rows once the duplicate is removed -> division by zero.
    result = DuplicateSensitivityStrategy().check(state, _python(state, "result = 1 / (len(df) - 2)"))
    assert result.outcome == OUTCOME_UNABLE
    assert "could not re-run" in result.reason


# ---- S6 cross-check -------------------------------------------------------------------------------


def _cross_check(calls: list[tuple[str, dict]]) -> VerificationResult:
    state = AnalysisState(task="t", dataframe=_with_duplicates(), dataset_info={})
    executor = ToolExecutor(ToolRegistry())
    observation = None
    for tool, arguments in calls:
        state.next_step()
        observation = executor.execute(state, tool, arguments)
    return CrossCheckStrategy().check(state, observation)


def test_a_cross_check_with_nothing_to_compare_is_unable_to_check():
    no_numbers = _cross_check(
        [("python_analysis", {"code": "result = 'West'"}), ("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 1})]
    )
    missing_step = _cross_check([("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 7})])
    assert no_numbers.outcome == missing_step.outcome == OUTCOME_UNABLE


def test_two_unnamed_lists_that_cannot_be_paired_are_unable_to_check():
    result = _cross_check(
        [
            ("python_analysis", {"code": "result = [1.0, 2.0, 3.0]"}),
            ("python_analysis", {"code": "result = [1.0, 2.0, 4.0]", "check_of": 1}),
        ]
    )
    assert result.outcome == OUTCOME_UNABLE
    assert "could not be paired" in result.reason


def test_a_passing_cross_check_says_how_much_of_the_results_it_compared():
    result = _cross_check(
        [
            ("python_analysis", {"code": "result = df.groupby('region')['sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data WHERE region = 'East'", "check_of": 1}),
        ]
    )
    assert result.outcome == OUTCOME_PASS
    assert (result.evidence["n_reference_numbers"], result.evidence["n_checked_numbers"], result.evidence["n_compared"]) == (2, 1, 1)
    assert "1 compared; the larger result has 2 numbers" in result.reason


def test_two_single_numbers_that_differ_are_a_failure():
    result = _cross_check(
        [
            ("python_analysis", {"code": "result = df['sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) + 1 FROM data", "check_of": 1}),
        ]
    )
    assert result.outcome == OUTCOME_FAILURE


# ---- answer support -------------------------------------------------------------------------------


def test_an_answer_after_an_unstable_step_is_unstable_and_after_an_unchecked_step_is_accepted():
    state = _state(_with_duplicates())
    _python(state, "result = df['sales'].sum()")
    state.record_verification(passed=False, reason="depends on duplicates", method="duplicate_sensitivity", outcome=OUTCOME_UNSTABLE)
    assert AnswerProvenanceCheck().check(state, "25", source_steps=[1]).outcome == OUTCOME_UNSTABLE

    state = _state(_with_duplicates())
    _python(state, "result = df['sales'].sum()")
    state.record_verification(passed=False, reason="could not compare", method="cross_check", outcome=OUTCOME_UNABLE)
    unchecked = AnswerProvenanceCheck().check(state, "25", source_steps=[1])
    assert (unchecked.outcome, unchecked.passed, unchecked.blocks_answer) == (OUTCOME_UNABLE, False, False)


# ---- M1 / C2: two budgets -------------------------------------------------------------------------


def _error_observation(state: AnalysisState):
    state.next_step()
    return state.record_observation("dummy", {}, ToolResult(tool_name="dummy", status=ToolStatus.ERROR, summary="failed", error="boom"))


def test_tool_errors_and_check_conclusions_use_separate_budgets(sample_state: AnalysisState):
    reviser = Reviser(max_revisions=2, max_tool_error_retries=2)
    tool_error = VerificationResult(passed=False, reason="boom", method="execution_status")
    check_failure = VerificationResult(passed=False, reason="empty", method="suspicious_output")
    obs = _error_observation(sample_state)

    for _ in range(2):
        decision = reviser.decide(sample_state, obs, tool_error)
        assert (decision.should_retry, decision.budget, decision.trigger) == (True, "tool_error", "tool_error")
        sample_state.record_revision("boom", decision.strategy, decision.should_retry, trigger=decision.trigger, budget=decision.budget)
    assert reviser.decide(sample_state, obs, tool_error).should_retry is False
    # Two tool errors used none of the budget for check conclusions.
    decision = reviser.decide(sample_state, None, check_failure)
    assert (decision.should_retry, decision.budget, decision.trigger) == (True, "check", "check_failure")
    assert (sample_state.tool_error_retries, sample_state.check_revisions) == (2, 0)


def test_an_unstable_result_is_counted_as_its_own_trigger(sample_state: AnalysisState):
    unstable = VerificationResult(passed=False, reason="depends on duplicates", method="duplicate_sensitivity", outcome=OUTCOME_UNSTABLE)
    decision = Reviser().decide(sample_state, None, unstable)
    assert (decision.should_retry, decision.budget, decision.trigger) == (True, "check", "check_unstable")


def test_counts_stop_growing_once_a_budget_is_used_up(sample_state: AnalysisState):
    reviser = Reviser(max_revisions=1)
    failure = VerificationResult(passed=False, reason="empty", method="suspicious_output")
    for _ in range(4):
        decision = reviser.decide(sample_state, None, failure)
        sample_state.record_revision("empty", decision.strategy, decision.should_retry, trigger=decision.trigger, budget=decision.budget)
    assert (sample_state.check_revisions, sample_state.revision_count) == (1, 1)
    assert [r.should_retry for r in sample_state.revisions] == [True, False, False, False]


def test_two_tool_errors_leave_the_check_budget_untouched_in_a_run(sample_df: pd.DataFrame):
    agent = _agent(
        [
            _call("python_analysis", code="result = 1 / 0"),
            _call("python_analysis", code="result = 2 / 0"),
            _call("python_analysis", code="result = None"),
            _call("python_analysis", code="result = float(df['sales'].sum())"),
            _answer("done"),
        ]
    )
    state = agent.run("total sales?", sample_df)
    assert (state.tool_error_retries, state.check_revisions, state.revision_count) == (2, 1, 3)
    assert [r.trigger for r in state.revisions] == ["tool_error", "tool_error", "check_failure"]
    assert all(r.should_retry for r in state.revisions)
    assert state.final_answer == "done"


def test_a_used_up_tool_error_budget_stops_those_retries_but_not_the_run(sample_df: pd.DataFrame):
    agent = _agent(
        [
            _call("python_analysis", code="result = 1 / 0"),
            _call("python_analysis", code="result = 2 / 0"),
            _call("python_analysis", code="result = 3 / 0"),  # third error: no retry is granted or counted
            _call("sql_analysis", query="SELECT COUNT(*) AS n FROM data"),  # another route is still open
            _answer("There are 12 rows.", source_steps=[4]),
        ]
    )
    state = agent.run("how many rows?", sample_df)
    assert [o.status.value for o in state.observations] == ["error", "error", "error", "success"]
    assert (state.tool_error_retries, state.check_revisions, state.revision_count) == (2, 0, 2)
    assert [(r.should_retry, r.action) for r in state.revisions][-1] == (False, "give_up")
    assert state.exhausted_budgets() == ["tool_error"]
    assert "NO RETRIES LEFT FOR TOOL ERRORS" in state.summary_for_llm()
    final = state.answer_attempts[-1]
    assert (final.origin, final.accepted, final.outcome, final.verified) == ("selector", True, OUTCOME_PASS, True)
    assert final_answer_summary(state)["outcome"] == OUTCOME_PASS


def test_a_run_never_goes_past_the_step_limit_however_many_errors_there_are(sample_df: pd.DataFrame):
    errors = [_call("python_analysis", code=f"result = {i} / 0") for i in range(1, 5)]
    agent = _agent(errors + ["Nothing could be computed."], max_steps=4)
    state = agent.run("how many rows?", sample_df)
    assert state.step_count == 4 and len(state.observations) == 4
    assert (state.tool_error_retries, state.revision_count) == (2, 2)  # the 3rd and 4th errors count nothing
    assert [r.should_retry for r in state.revisions] == [True, True, False, False]
    final = state.answer_attempts[-1]
    assert (final.origin, final.outcome, final.verified) == ("max_steps", "unchecked", None)


# ---- C3: rollback ---------------------------------------------------------------------------------


def _sales_with_gap() -> pd.DataFrame:
    return pd.DataFrame({"sales": [1.0, None, 3.0]})


def test_a_failed_step_does_not_change_the_working_dataset():
    agent = _agent(
        [
            _call("python_analysis", code="df = df.dropna()\nresult = df[df['sales'] < 0]"),  # empty result -> failure
            _call("python_analysis", code="result = len(df)"),
            _answer("3"),
        ]
    )
    state = agent.run("how many rows?", _sales_with_gap())

    assert state.verifications[0].outcome == OUTCOME_FAILURE
    assert len(state.dataframe) == 3  # the dropna of the failed step was undone
    change = state.working_frame_changes[0]
    assert change["rolled_back"] is True and "result is an empty dataframe" in change["rollback_reason"]
    assert state.observations[1].data["value"] == 3  # the next step read the dataset as it was before
    assert "DATA_ROLLED_BACK" in [e.event_type.value for e in state.events]
    prompt = state.summary_for_llm()
    assert "unchanged from the input" in prompt and "undone" in prompt
    step = next(s for s in build_trajectory(state) if s.step_index == 1)
    assert step.state_update["working_dataset_rolled_back"] is True


def test_a_step_that_passes_keeps_its_change_to_the_working_dataset():
    agent = _agent([_call("python_analysis", code="df = df.dropna()\nresult = len(df)"), _answer("2")])
    state = agent.run("how many rows?", _sales_with_gap())
    assert len(state.dataframe) == 2
    assert state.working_frame_changes[0]["rolled_back"] is False


def test_unstable_and_unable_to_check_steps_are_not_rolled_back():
    # unable to check: cleaning only, no result value
    agent = _agent([_call("python_analysis", code="df = df.dropna()\nresult = None"), _answer("cleaned")])
    state = agent.run("clean it", _sales_with_gap())
    assert state.verifications[0].outcome == OUTCOME_UNABLE
    assert len(state.dataframe) == 2 and state.revisions == []
    # The unchecked step does not hold the answer back, and the answer is not reported as a pass either.
    final = state.answer_attempts[-1]
    assert (final.accepted, final.outcome, final.verified) == (True, OUTCOME_UNABLE, None)

    # unstable: the result depends on duplicate rows; the new column stays
    agent = _agent(
        [
            _call("python_analysis", code="df['double'] = df['sales'] * 2\nresult = float(df['sales'].sum())"),
            _call("python_analysis", code="result = float(df.drop_duplicates()['double'].sum())"),
            _answer("30.0"),
        ]
    )
    state = agent.run("total?", _with_duplicates())
    assert state.verifications[0].outcome == OUTCOME_UNSTABLE
    assert state.working_frame_changes[0]["rolled_back"] is False
    assert "double" in state.dataframe.columns
    assert state.revisions[0].trigger == "check_unstable"
    assert state.failed_actions() == []  # unstable is not a failed action
    assert state.completed_actions[0].verification == "UNSTABLE"


def test_the_answer_returned_when_an_unstable_result_is_never_resolved_is_labelled_unstable():
    agent = _agent(
        [_call("python_analysis", code="result = float(df['sales'].sum())"), _answer("25.0", [1]), _answer("25.0", [1])],
        max_revisions=2,
    )
    state = agent.run("total?", _with_duplicates())
    final = state.answer_attempts[-1]
    assert (final.accepted, final.outcome, final.verified) == (True, OUTCOME_UNSTABLE, False)
    assert state.check_revisions == 2


def test_verification_disabled_commits_changes_and_marks_the_answer_unchecked():
    agent = _agent([_call("python_analysis", code="df = df.dropna()\nresult = None"), _answer("x")], verification_enabled=False)
    state = agent.run("clean", _sales_with_gap())
    assert len(state.dataframe) == 2
    assert (state.answer_attempts[-1].outcome, state.answer_attempts[-1].verified) == ("unchecked", None)


# ---- reading a run saved before outcomes existed --------------------------------------------------


def test_a_saved_run_without_outcomes_is_still_summarised():
    from evaluation.run_store import summarize_run

    old_log = {
        "task": "t",
        "observations": [{"step": 1, "tool_name": "python_analysis", "status": "success", "tool_input": {}}],
        "verifications": [
            {"step": 1, "scope": "step", "passed": False, "method": "duplicate_sensitivity", "reason": "changes",
             "evidence": {"failed_checks": ["duplicate_sensitivity"]}},
        ],
        "revisions": [{"step": 1, "trigger_reason": "changes", "action": "recompute_with_data_cleaning"}],
        "answer_attempts": [{"step": 2, "answer": "25", "verified": False, "accepted": True}],
    }
    summary = summarize_run(old_log)
    assert summary["steps"][0]["verification"] == "failed"
    assert summary["steps"][0]["outcome"] == OUTCOME_FAILURE
    assert summary["final_answer"]["outcome"] == OUTCOME_FAILURE
