"""Answer provenance (RELIABILITY.md section 8; registry A3 and the tightened A2).

The provenance check decides whether the steps a model names as the source of
its answer really returned what the answer states, and whether anything in
their chain stands against it. It establishes traceability, not correctness:
a pass here does not mean the answer is right.

The numbered comments refer to the cases listed for stage 2.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.answer_checks import AnswerProvenanceCheck, NumericGroundingCheck
from agent.core import Agent, AgentConfig
from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.provenance import infer_candidate_steps, normalize_declared_steps, source_chain
from agent.selector import FixedSequenceSelector, ToolSelector
from agent.state import (
    OUTCOME_FAILURE,
    OUTCOME_PASS,
    OUTCOME_PASS_DISCLOSED,
    OUTCOME_UNABLE,
    OUTCOME_UNSTABLE,
    AnalysisState,
    AnswerAttempt,
)
from agent.trajectory import build_trajectory, final_answer_summary
from agent.verifier import Verifier
from backend.api.schemas import FinalAnswerOut, StepAnswerOut
from evaluation.run_store import summarize_run
from tools.registry import ToolRegistry


def _sales() -> pd.DataFrame:
    return pd.DataFrame({"region": ["West", "East", "West"], "sales": [10.0, 5.0, 20.0]})


def _with_duplicates() -> pd.DataFrame:
    return pd.DataFrame({"region": ["West", "East", "West"], "sales": [10.0, 5.0, 10.0]})


def _state(df: pd.DataFrame | None = None, task: str = "What are total sales?") -> AnalysisState:
    return AnalysisState(task=task, dataframe=_sales() if df is None else df, dataset_info={})


def _step(state: AnalysisState, tool: str, **arguments):
    """Run one tool call the way the agent does: execute, check, and undo the
    step's data change if its check failed."""
    state.next_step()
    observation = ToolExecutor(ToolRegistry()).execute(state, tool, arguments)
    check = Verifier().verify(state, observation)
    state.record_verification(
        check.passed, check.reason, check.method, check.evidence, check.confidence, outcome=check.outcome, issues=check.issues
    )
    if check.outcome == OUTCOME_FAILURE:
        state.rollback_working_dataframe(check.reason)
    return check


def _python(state: AnalysisState, code: str, **extra):
    return _step(state, "python_analysis", code=code, **extra)


def _trace(state: AnalysisState, answer: str, source_steps: list[int] | None):
    result = AnswerProvenanceCheck().check(state, answer, source_steps)
    return result, result.evidence["provenance"]


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        ("Mann-Whitney U test gives U = 30, p = 0.004329; Cohen's d = 3.459.", OUTCOME_PASS),
        ("Mann-Whitney U = 30; t-test p = 0.004329; Cohen’s d = 3.459.", OUTCOME_UNABLE),
        ("Mann-Whitney U = 30, p = 0.004329; Hedges' g = 3.459.", OUTCOME_UNABLE),
    ],
)
def test_statistic_names_attach_to_their_own_numbers(answer, outcome):
    state = _state()
    _python(state, "result = {'mannwhitney_U': 30, 'mannwhitney_p': 0.004329, 'cohens_d': 3.459}")
    result, _ = _trace(state, answer, [1])
    assert result.outcome == outcome


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps=None) -> str:
    return json.dumps({"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "ready"})


def _agent(responses: list[str], **config) -> Agent:
    config.setdefault("task_understanding_enabled", False)
    return Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=AgentConfig(**config))


# ---- 1-3: the declared step itself ----------------------------------------------------------------


def test_01_a_declared_step_that_returned_the_number_is_a_verified_source():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")
    result, record = _trace(state, "Total sales are 35.0.", [1])

    assert result.outcome == OUTCOME_PASS and result.method == "answer_provenance"
    assert record["declared_source_steps"] == [1]
    assert record["verified_source_steps"] == [1] and record["source_chain"] == [1]
    assert record["inferred_source_steps"] == []  # nothing had to be guessed
    assert record["status"] == "verified"


def test_02_a_declared_step_that_does_not_exist_is_a_failure():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")
    result, record = _trace(state, "Total sales are 35.0.", [7])

    assert result.outcome == OUTCOME_FAILURE and "do not exist" in result.reason
    assert record["declared_source_steps"] == [7] and record["verified_source_steps"] == []
    assert record["status"] == "rejected"


def test_03_a_declared_step_that_raised_an_error_is_a_failure():
    state = _state()
    _python(state, "result = 1 / 0")
    result, record = _trace(state, "Total sales are 35.0.", [1])

    assert result.outcome == OUTCOME_FAILURE and "raised an error" in result.reason
    assert record["verified_source_steps"] == []


# ---- 4-5: where a number may come from ------------------------------------------------------------


def test_04_the_same_number_in_a_step_that_was_not_declared_is_a_source_conflict():
    state = _state()
    _python(state, "result = len(df)")  # returns 3
    _python(state, "result = float(df['sales'].sum())")  # returns 35.0
    result, record = _trace(state, "Total sales are 35.0.", [1])

    assert result.outcome == OUTCOME_FAILURE
    assert "source conflict" in result.reason and "step(s) [2]" in result.reason
    assert record["verified_source_steps"] == []  # step 2 is not promoted to a source on its own
    assert [(n["text"], n["status"], n["elsewhere_steps"]) for n in record["numbers"]] == [("35.0", "found_elsewhere", [2])]


def test_05_a_number_that_only_occurs_in_code_is_not_a_computed_result():
    state = _state()
    _python(state, "threshold = 42.5\nresult = len(df)")
    answer = "The value is 42.5."

    grounding = NumericGroundingCheck().check(state, answer)
    assert grounding.outcome == OUTCOME_FAILURE and "no step returned" in grounding.reason
    result, record = _trace(state, answer, [1])
    assert result.outcome == OUTCOME_UNABLE  # the declared step returned nothing the answer states
    assert record["verified_source_steps"] == [] and record["numbers"][0]["status"] == "unsupported"
    assert record["status"] == "undetermined"  # no source at all was established
    combined = Verifier().verify_final(state, answer, [1])
    assert (combined.outcome, combined.method) == (OUTCOME_FAILURE, "answer_grounding")


def test_05_a_number_repeated_from_the_task_is_allowed_but_is_not_a_computed_result():
    state = _state(task="Is the mean sale above 12.5?")
    _python(state, "result = bool(df['sales'].mean() > 12.5)")
    answer = "It is not above 12.5."

    grounding = NumericGroundingCheck().check(state, answer)
    assert grounding.outcome == OUTCOME_PASS and grounding.evidence["task_numbers"] == ["12.5"]
    assert grounding.evidence["n_computed"] == 0  # allowed, and reported as not computed
    result, record = _trace(state, answer, [1])
    assert record["numbers"][0]["status"] == "task_given"
    assert result.outcome == OUTCOME_UNABLE and record["verified_source_steps"] == []


# ---- 6-7: nothing to go on ------------------------------------------------------------------------


def test_06_an_answer_that_declares_no_source_is_unable_to_check_with_a_labelled_guess():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")
    result, record = _trace(state, "Total sales are 35.0.", None)

    assert (result.outcome, result.passed, result.blocks_answer) == (OUTCOME_UNABLE, False, False)
    assert record["status"] == "undetermined"
    assert record["declared_source_steps"] is None and record["verified_source_steps"] == []
    assert record["inferred_source_steps"] == [1]  # a guess, kept apart from the two fields above
    assert "a guess, not a verified source" in result.reason


def test_07_a_text_conclusion_is_tied_to_a_step_only_when_the_step_returned_that_one_label():
    state = _state()
    _python(state, "result = df.groupby('region')['sales'].sum()")  # lists every region
    _python(state, "result = df.groupby('region')['sales'].sum().idxmax()")  # returns 'West'

    listed, record = _trace(state, "West has the highest sales.", [1])
    assert listed.outcome == OUTCOME_UNABLE and record["verified_source_steps"] == []
    assert "nothing the answer states could be tied" in listed.reason

    single, record = _trace(state, "West has the highest sales.", [2])
    assert single.outcome == OUTCOME_PASS
    assert record["matched_label"] == {"step": 2, "label": "west"} and record["verified_source_steps"] == [2]

    wrong_label, _ = _trace(state, "East has the highest sales.", [2])
    assert wrong_label.outcome == OUTCOME_UNABLE


# ---- 8-11: the chain of the source ----------------------------------------------------------------


def test_08_a_source_step_whose_check_failed_and_was_not_redone_rejects_the_answer():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")
    _step(state, "sql_analysis", query="SELECT SUM(sales) + 1 AS s FROM data", check_of=1)  # disagrees -> failure
    result, record = _trace(state, "Total sales are 36.0.", [2])

    assert result.outcome == OUTCOME_FAILURE
    assert "source step 2 failed its check" in result.reason
    assert record["chain_issues"][0]["kind"] == "step_check"


def test_09_an_unstable_source_step_makes_the_answer_unstable_not_passed_and_not_failed():
    state = _state(_with_duplicates())
    assert _python(state, "result = float(df['sales'].sum())").outcome == OUTCOME_UNSTABLE
    result, record = _trace(state, "Total sales are 25.0.", [1])

    assert (result.outcome, result.passed, result.blocks_answer) == (OUTCOME_UNSTABLE, False, True)
    assert record["status"] == "unstable" and record["verified_source_steps"] == [1]


def test_09b_a_stated_choice_in_the_chain_is_passed_on_as_a_disclosed_pass():
    state = _state(_with_duplicates())
    _python(state, "result = float(df['sales'].sum())", keep_duplicates=True)
    result, record = _trace(state, "Total sales are 25.0.", [1])
    assert result.outcome == OUTCOME_PASS_DISCLOSED and record["disclosed_steps"] == [1]


def test_10_an_unresolved_cross_check_disagreement_with_the_source_rejects_the_answer():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")  # the source: passes its own checks
    _step(state, "sql_analysis", query="SELECT SUM(sales) + 1 AS s FROM data", check_of=1)  # disagrees with it
    disputed, record = _trace(state, "Total sales are 35.0.", [1])

    assert disputed.outcome == OUTCOME_FAILURE
    assert record["chain_issues"][0]["kind"] == "cross_check_dispute"
    assert "cross-check at step 2 disagrees with source step 1" in disputed.reason

    _step(state, "sql_analysis", query="SELECT SUM(sales) AS s FROM data", check_of=1)  # a later check agrees
    resolved, _ = _trace(state, "Total sales are 35.0.", [1])
    assert resolved.outcome == OUTCOME_PASS


def test_11_a_failed_step_that_was_redone_does_not_count_against_the_step_that_replaced_it():
    state = _state()
    assert _python(state, "result = df[df['sales'] < 0]").outcome == OUTCOME_FAILURE  # empty result
    _python(state, "result = float(df['sales'].sum())")
    result, record = _trace(state, "Total sales are 35.0.", [2])

    assert result.outcome == OUTCOME_PASS and record["source_chain"] == [2]


# ---- 12-15: what is and is not part of the chain --------------------------------------------------


def test_12_a_failed_step_outside_the_chain_does_not_reject_the_answer():
    state = _state()
    _python(state, "result = 1 / 0")  # an unrelated tool error
    _python(state, "result = float(df['sales'].sum())")
    result, record = _trace(state, "Total sales are 35.0.", [2])
    assert result.outcome == OUTCOME_PASS and record["chain_issues"] == []


def test_13_a_later_unrelated_failed_check_does_not_reject_an_answer_computed_earlier():
    state = _state()
    _step(state, "data_inspection", aspect="overview")
    _python(state, "result = len(df)")
    _python(state, "result = float(df['sales'].sum())")  # step 3: the answer
    _python(state, "result = float(df['sales'].mean())")
    assert _python(state, "result = df[df['sales'] < 0]").outcome == OUTCOME_FAILURE  # step 5: unrelated

    result, record = _trace(state, "Total sales are 35.0.", [3])
    assert result.outcome == OUTCOME_PASS and record["source_chain"] == [3]
    # The whole answer check agrees: nothing else rejects it because of step 5.
    assert Verifier().verify_final(state, "Total sales are 35.0.", [3]).outcome == OUTCOME_PASS


def test_14_a_failed_upstream_cleaning_step_whose_change_is_still_in_effect_rejects_the_answer():
    # A run recorded before failed steps were rolled back: the cleaning step failed
    # its check, yet its change stayed and the answer was computed on top of it.
    state = _state()
    state.next_step()
    ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": "df = df[df['sales'] > 5]\nresult = len(df)"})
    state.record_verification(passed=False, reason="cleaning was judged wrong", method="suspicious_output")
    _python(state, "result = float(df['sales'].sum())")  # 30.0, computed on the changed data

    assert source_chain(state, [2]) == [1, 2]
    result, record = _trace(state, "Total sales are 30.0.", [2])
    assert result.outcome == OUTCOME_FAILURE
    assert "upstream step that changed the data 1 failed its check" in result.reason


def test_15_a_rolled_back_cleaning_step_is_not_carried_into_the_chain_of_later_steps():
    state = _state()
    failed = _python(state, "df = df[df['sales'] > 5]\nresult = df[df['sales'] < 0]")  # empty result -> failure
    assert failed.outcome == OUTCOME_FAILURE and state.working_frame_changes[0]["rolled_back"] is True
    _python(state, "result = float(df['sales'].sum())")  # 35.0: computed on the data as it was before

    assert source_chain(state, [2]) == [2]
    result, record = _trace(state, "Total sales are 35.0.", [2])
    assert result.outcome == OUTCOME_PASS and record["source_chain"] == [2]


def test_15b_an_upstream_change_that_is_in_effect_belongs_to_the_chain_and_its_outcome_counts():
    state = _state()
    _python(state, "df = df[df['sales'] > 5]\nresult = len(df)")  # passes; the change stays
    _python(state, "result = float(df['sales'].sum())")
    passed, record = _trace(state, "Total sales are 30.0.", [2])
    assert passed.outcome == OUTCOME_PASS and record["source_chain"] == [1, 2]



def test_15c_an_upstream_cleaning_step_without_a_result_of_its_own_does_not_downgrade_the_answer():
    # Registry Q24. Two cleaning steps that do the same thing to the data must lead to
    # the same answer outcome, whether or not the snippet happens to return a value:
    # no check looks at what a cleaning step did to the data in either case.
    answers = {}
    for cleaning in ("df = df[df['sales'] > 5]\nresult = len(df)", "df = df[df['sales'] > 5]\nresult = None"):
        state = _state()
        step_check = _python(state, cleaning)
        _python(state, "result = float(df['sales'].sum())")
        answers[cleaning], record = _trace(state, "Total sales are 30.0.", [2])
        assert record["source_chain"] == [1, 2] and record["status"] == "verified"
    returns_value, returns_none = answers.values()
    assert returns_value.outcome == returns_none.outcome == OUTCOME_PASS

    # The step itself is still recorded as not checked -- it is not turned into a pass.
    assert step_check.outcome == OUTCOME_UNABLE
    assert record["unchecked_upstream_steps"] == [1] and record["chain_issues"] == []
    assert "upstream step that changed the data 1 could not be checked" in record["notes"][0]


def test_15d_a_source_step_that_could_not_be_checked_still_makes_the_answer_unable_to_check():
    state = _state(_with_duplicates())
    # 3 rows -> 1.0; with the duplicate removed the re-run divides by zero, so the
    # sensitivity of this very result is unknown.
    assert _python(state, "result = 1 / (len(df) - 2)").outcome == OUTCOME_UNABLE
    result, record = _trace(state, "The ratio is 1.0.", [1])

    assert (result.outcome, result.passed) == (OUTCOME_UNABLE, False)
    assert record["verified_source_steps"] == [1] and record["unchecked_upstream_steps"] == []
    # The source is known; what is missing is a check. That is not "source undetermined".
    assert record["status"] == "verified_incomplete"


def test_15e_an_upstream_step_that_failed_or_is_unstable_still_counts():
    state = _state(_with_duplicates())
    assert _python(state, "df['total'] = df['sales'].sum()\nresult = float(df['sales'].sum())").outcome == OUTCOME_UNSTABLE
    _python(state, "result = len(df.drop_duplicates())")
    result, record = _trace(state, "There are 2 distinct rows.", [2])
    assert record["source_chain"] == [1, 2] and result.outcome == OUTCOME_UNSTABLE


# ---- 16-17: what a matching number does and does not show -----------------------------------------


def test_16_an_equal_number_under_a_different_name_does_not_support_the_conclusion():
    state = _state(task="What is the growth rate?")
    _python(state, "result = {'total_revenue': 120.0}")
    _python(state, "result = {'growth_rate': 120.0}")
    answer = "The growth rate is 120.0."

    other_quantity, record = _trace(state, answer, [1])
    assert other_quantity.outcome == OUTCOME_UNABLE and record["verified_source_steps"] == []
    assert record["numbers"][0]["status"] == "named_differently" and record["numbers"][0]["names"] == ["total_revenue"]
    assert "an equal number alone does not show" in other_quantity.reason

    same_quantity, record = _trace(state, answer, [2])
    assert same_quantity.outcome == OUTCOME_PASS
    assert (record["numbers"][0]["status"], record["numbers"][0]["names"]) == ("supported", ["growth_rate"])

    both, record = _trace(state, answer, [1, 2])
    assert both.outcome == OUTCOME_PASS and record["verified_source_steps"] == [2]  # step 1 verified nothing


def test_17_several_numbers_from_several_declared_steps():
    state = _state()
    _python(state, "result = float(df['sales'].sum())")  # 35.0
    _python(state, "result = df.groupby('region')['sales'].sum()")  # West 30.0, East 5.0
    answer = "Total sales are 35.0, of which West accounts for 30.0."

    complete, record = _trace(state, answer, [1, 2])
    assert complete.outcome == OUTCOME_PASS and record["verified_source_steps"] == [1, 2]
    assert {n["text"]: n["steps"] for n in record["numbers"]} == {"35.0": [1], "30.0": [2]}

    incomplete, record = _trace(state, answer, [1])
    assert incomplete.outcome == OUTCOME_FAILURE and "30.0 (returned by step(s) [2])" in incomplete.reason


# ---- 18: runs recorded without a declaration ------------------------------------------------------


def test_18_a_run_saved_without_source_steps_is_read_as_not_recorded_never_as_a_declaration():
    old_log = {
        "task": "t",
        "observations": [{"step": 1, "tool_name": "python_analysis", "status": "success", "tool_input": {}}],
        "verifications": [{"step": 1, "scope": "step", "passed": True, "method": "execution_status", "reason": "ok", "evidence": {}}],
        "revisions": [],
        "answer_attempts": [{"step": 2, "answer": "35.0", "verified": True, "accepted": True}],
    }
    source = summarize_run(old_log)["final_answer"]["source"]
    assert source == {"status": "not_recorded", "declared": None, "verified": [], "inferred": []}

    attempt = AnswerAttempt(step=2, answer="35.0", verified=True)  # as an old caller would build it
    assert attempt.provenance == {} and attempt.outcome == OUTCOME_PASS
    StepAnswerOut.model_validate({"text": "35.0", "verified": True})  # old payloads still validate
    FinalAnswerOut.model_validate({"text": "35.0", "verified": True})


def test_18b_candidate_steps_inferred_for_an_undeclared_answer_are_a_guess_and_kept_apart():
    state = _state(task="How do sales compare with 400?")
    _python(state, "result = float(df['sales'].sum())")
    _step(state, "sql_analysis", query="SELECT SUM(sales) AS s FROM data", check_of=1)

    # 35.0: the step that computed it is preferred over the step that only re-checked it; 400 is from the task.
    assert infer_candidate_steps(state, "Sales are 35.0, far below 400.") == [1]
    _, record = _trace(state, "Sales are 35.0, far below 400.", None)
    assert record["inferred_source_steps"] == [1]
    assert record["declared_source_steps"] is None and record["verified_source_steps"] == [] and record["source_chain"] == []


# ---- the declaration: parsing never fails ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None), ("abc", None), ({"step": 1}, None), ([], None), (True, None), (["x", None, {}], None),
        ([1, "2", 2.0, "x", True, 0, -3, 2], [1, 2]), (3, [3]), ("4", [4]), ([1.5], None),
    ],
)
def test_a_malformed_source_declaration_is_no_declaration_and_never_an_error(raw, expected):
    assert normalize_declared_steps(raw) == expected


def test_the_selector_reads_source_steps_leniently(sample_state: AnalysisState):
    def decide(extra: dict):
        payload = {"action": "final_answer", "final_answer": "done", "reason": "r", **extra}
        return ToolSelector(MockLLM([json.dumps(payload)]), ToolRegistry()).select(sample_state)

    assert decide({"source_steps": [2, 3]}).source_steps == [2, 3]
    assert decide({}).source_steps is None  # the field is optional
    assert decide({"source_steps": "the second step"}).source_steps is None
    assert decide({"source_steps": {"a": 1}}).action == "final_answer"  # still a valid answer
    assert FixedSequenceSelector([]).select(sample_state).source_steps is None  # a fixed-order agent declares nothing


# ---- through the agent: state, events, trajectory, API schema --------------------------------------


def test_provenance_is_kept_in_the_state_the_event_log_the_trajectory_and_the_api_schema():
    agent = _agent([_call("python_analysis", code="result = float(df['sales'].sum())"), _answer("Total sales are 35.0.", [1])])
    state = agent.run("What are total sales?", _sales())

    attempt = state.answer_attempts[-1]
    assert (attempt.outcome, attempt.verified) == (OUTCOME_PASS, True)
    assert attempt.provenance["declared_source_steps"] == [1] and attempt.provenance["verified_source_steps"] == [1]

    # log
    logged = state.to_log_dict()["answer_attempts"][-1]["provenance"]
    assert (logged["status"], logged["source_chain"]) == ("verified", [1])
    json.dumps(state.to_log_dict(), default=str)
    assert next(v for v in state.verifications if v.scope == "final").evidence["provenance"]["status"] == "verified"

    # events
    started = next(e for e in state.events if e.event_type.value == "VERIFICATION_STARTED" and e.action == "final_answer")
    assert started.metadata["declared_source_steps"] == [1]
    final = next(e for e in state.events if e.event_type.value == "FINAL_RESULT")
    assert final.metadata["outcome"] == OUTCOME_PASS
    assert final.metadata["provenance"] == {
        "declared_source_steps": [1], "verified_source_steps": [1], "inferred_source_steps": [], "source_chain": [1], "status": "verified",
    }

    # trajectory and API schema
    answer_step = build_trajectory(state)[-1]
    assert answer_step.answer["provenance"]["verified_source_steps"] == [1]
    assert StepAnswerOut.model_validate(answer_step.answer).provenance["status"] == "verified"
    summary = final_answer_summary(state)
    assert FinalAnswerOut.model_validate(summary).provenance["declared_source_steps"] == [1]
    assert summarize_run(state.to_log_dict())["final_answer"]["source"] == {
        "status": "verified", "declared": [1], "verified": [1], "inferred": [],
    }


def test_a_source_conflict_sends_the_answer_back_and_the_corrected_declaration_is_accepted():
    agent = _agent(
        [
            _call("python_analysis", code="result = len(df)"),
            _call("python_analysis", code="result = float(df['sales'].sum())"),
            _answer("Total sales are 35.0.", [1]),  # names the wrong step
            _answer("Total sales are 35.0.", [2]),
        ]
    )
    state = agent.run("What are total sales?", _sales())

    first, second = state.answer_attempts
    assert (first.accepted, first.outcome, first.provenance["status"]) == (False, OUTCOME_FAILURE, "rejected")
    assert (second.accepted, second.outcome, second.provenance["verified_source_steps"]) == (True, OUTCOME_PASS, [2])
    assert state.revisions[0].action == "verify_answer_sources"
    assert "source conflict" in state.summary_for_llm()  # the model is told what to check


def test_an_undeclared_answer_is_returned_as_source_undetermined_not_as_a_pass_and_not_rejected():
    agent = _agent([_call("python_analysis", code="result = float(df['sales'].sum())"), _answer("Total sales are 35.0.")])
    state = agent.run("What are total sales?", _sales())

    attempt = state.answer_attempts[-1]
    assert (attempt.accepted, attempt.outcome, attempt.verified) == (True, OUTCOME_UNABLE, None)
    assert attempt.provenance["status"] == "undetermined" and attempt.provenance["inferred_source_steps"] == [1]
    assert state.revisions == []  # unable to check starts no revision
    assert build_trajectory(state)[-1].status == "completed"  # returned, not rejected


def test_a_fixed_order_agent_and_an_unchecked_answer_record_what_was_and_was_not_established():
    fixed = _agent(
        ["There are 3 rows and total sales are 35.0."],  # the best-effort summary a fixed-order run ends with
        tool_selection_mode="fixed",
        fixed_tool_sequence=["data_inspection"],
        fixed_fill_arguments_with_llm=False,
    )
    state = fixed.run("Describe the data.", _sales())
    attempt = state.answer_attempts[-1]
    assert attempt.provenance["declared_source_steps"] is None and attempt.provenance["status"] in ("undetermined", "rejected")
    assert attempt.verified is not True  # never a pass without a verified source

    unchecked = _agent([_answer("Total sales are 35.0.", [1])], verification_enabled=False)
    state = unchecked.run("What are total sales?", _sales())
    provenance = state.answer_attempts[-1].provenance
    assert state.answer_attempts[-1].outcome == "unchecked"
    assert provenance["declared_source_steps"] == [1]  # kept as what the model said ...
    assert provenance["verified_source_steps"] == [] and provenance["status"] == "not_checked"  # ... and nothing more
