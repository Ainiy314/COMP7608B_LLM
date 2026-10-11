"""Dynamic tool selection on real tasks (T06, T09, T17, T19 of data/tasks.json).

The LLM is ``ReactiveLLM``: a test double that decides *only* from the state
rendering in its prompt (see tests/support/reactive_llm.py). So every
behaviour asserted here -- what runs first, that tool results reach the next
decision, that the tool changes after an error, that a failed verification
triggers a revision -- can only have come through the agent's state, not
from a script.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from agent.core import Agent, AgentConfig
from agent.numbers import extract_numbers
from agent.state import AnalysisState
from evaluation.scoring import score_answer
from evaluation.tasks import EvalTask, load_tasks
from tests.support.reactive_llm import ReactiveLLM
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT

TASK_IDS = ["T06", "T09", "T17", "T19"]
DUPLICATE_FAILURE = "result changes when 12 exact duplicate rows are removed"


@pytest.fixture(scope="module")
def tasks() -> dict[str, EvalTask]:
    return {t.task_id: t for t in load_tasks(REPO_ROOT / "data" / "tasks.json")}


@pytest.fixture(scope="module")
def dirty_df() -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / "data" / "dirty_sales.csv")


def _run(task: EvalTask, df: pd.DataFrame, careful: bool, **config) -> tuple[AnalysisState, ReactiveLLM]:
    llm = ReactiveLLM(careful=careful)
    agent = Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig(**config))
    return agent.run(task.question, df.copy()), llm


def _tools(state: AnalysisState) -> list[str]:
    return [a.tool for a in state.completed_actions]


# ---- step 1 and the flow of results into the next decision ---------------------------------------


@pytest.mark.parametrize("careful", [True, False])
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_first_step_is_inspection_and_its_real_result_reaches_the_second_decision(tasks, dirty_df, task_id, careful):
    state, llm = _run(tasks[task_id], dirty_df, careful)

    first, second = llm.selection_prompts[0], llm.selection_prompts[1]
    assert state.tool_selections[0].selected_tool == "data_inspection"
    assert "COMPLETED ACTIONS: none yet" in first and "DATA-QUALITY FINDINGS: none established yet" in first
    assert tasks[task_id].question in first  # the original task is in every decision

    inspection = state.observations[0]
    assert inspection.view.splitlines()[0] in second  # the compact result itself, line for line
    assert "exact duplicate rows: 12" in second
    assert "[non_numeric_text] sales" in second
    assert "12 rows are exact duplicates of an earlier row" in second  # ... and as an established finding
    assert "[step 1] data_inspection(aspect='overview') -> success | verification: PASS" in second


@pytest.mark.parametrize("careful", [True, False])
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_computed_value_reaches_the_decision_that_answers_and_is_correct(tasks, dirty_df, task_id, careful):
    task = tasks[task_id]
    state, llm = _run(task, dirty_df, careful)

    computation = next(o for o in reversed(state.observations) if o.tool_name == "python_analysis" and o.status.value == "success")
    assert computation.view in llm.selection_prompts[-1]  # the number the answer quotes was in the prompt
    assert str(computation.data["value"]) in state.final_answer
    assert score_answer(task.ground_truth, state.final_answer).correct is True
    assert [a.verified for a in state.answer_attempts] == [True]


# ---- careful: findings shape the very first computation --------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_findings_in_the_state_lead_to_a_cleaned_computation_without_any_failure(tasks, dirty_df, task_id):
    state, llm = _run(tasks[task_id], dirty_df, careful=True)

    assert _tools(state) == ["data_inspection", "python_analysis"]
    assert "drop_duplicates" in state.completed_actions[1].arguments["code"]
    assert state.revisions == [] and state.failed_actions() == []
    assert {f.kind for f in state.findings} >= {"duplicates", "non_numeric_text", "outliers", "negative_values"}
    assert state.completed_actions[1].subtask == "compute with the data problems handled"


# ---- sloppy: a failed verification is what changes the next choice -------------------------------------


@pytest.mark.parametrize("task_id", ["T06", "T09", "T19"])
def test_failed_verification_triggers_revision_and_a_different_next_action(tasks, dirty_df, task_id):
    task = tasks[task_id]
    state, llm = _run(task, dirty_df, careful=False)

    assert _tools(state) == ["data_inspection", "python_analysis", "python_analysis"]
    naive, revised = state.completed_actions[1], state.completed_actions[2]

    # the first computation is the naive answer; the check finds that it depends on
    # duplicate rows. That is "unstable", not a failed check, and it still starts a revision.
    assert float(state.observations[1].data["value"]) == pytest.approx(task.metadata["naive_answer"], rel=1e-6)
    assert naive.verification == "UNSTABLE" and "drop_duplicates" not in naive.arguments["code"]
    assert naive.failed is False
    assert DUPLICATE_FAILURE in naive.verification_reason
    assert state.revisions[0].action == "recompute_with_data_cleaning"
    assert state.revisions[0].should_retry is True
    assert (state.revisions[0].trigger, state.revisions[0].budget) == ("check_unstable", "check")

    # the failure -- with its reason -- is in the very next decision's input
    after_failure = llm.selection_prompts[2]
    assert "the result is unstable (not a failure): " + DUPLICATE_FAILURE in after_failure
    assert "FAILED OR REJECTED ATTEMPTS" not in after_failure  # an unstable result is not a failed attempt
    assert "UNSTABLE RESULTS (not failures; the same call unchanged gives the same result)" in after_failure
    assert "OPEN FAILURES (not yet redone successfully): step 2 duplicate_sensitivity" in after_failure
    assert "LAST REVISION: action=recompute_with_data_cleaning" in after_failure
    assert "duplicates_affect_result" in after_failure  # the exposed data problem is now a finding

    # ... and the model acts on it: a changed computation that handles duplicates, which then verifies
    assert revised.arguments != naive.arguments and "drop_duplicates" in revised.arguments["code"]
    assert revised.verification == "PASS"
    assert state.verification_status()["open_failures"] == []
    assert score_answer(task.ground_truth, state.final_answer).correct is True


def test_t17_tool_choice_changes_after_the_real_error_observation(tasks, dirty_df):
    state, llm = _run(tasks["T17"], dirty_df, careful=False)

    assert _tools(state) == ["data_inspection", "statistical_analysis", "python_analysis", "python_analysis"]
    failed_stat = state.completed_actions[1]
    assert failed_stat.status == "error" and "could not convert string to float" in state.observations[1].error

    # the real error text -- not a canned string -- is what the next decision saw
    after_error = llm.selection_prompts[2]
    assert "result: ERROR: could not convert string to float" in after_error
    assert "statistical_analysis(test='ttest_ind'" in after_error

    # a different tool family follows; the guardrail never had to intervene
    assert state.tool_selections[2].selected_tool == "python_analysis"
    assert state.revisions[0].action == "retry_with_corrected_arguments"

    # ... and the naive python result is then found unstable and revised again.
    # The tool error and the unstable result draw on different budgets.
    assert state.completed_actions[2].verification == "UNSTABLE"
    assert state.revisions[1].action == "recompute_with_data_cleaning"
    assert [r.budget for r in state.revisions] == ["tool_error", "check"]
    assert (state.tool_error_retries, state.check_revisions) == (1, 1)
    assert score_answer(tasks["T17"].ground_truth, state.final_answer).correct is True


# ---- what the model reports flows into the state ----------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_selection_records_candidate_evaluation_objective_and_interpretation(tasks, dirty_df, task_id):
    state, llm = _run(tasks[task_id], dirty_df, careful=False)

    for selection in state.tool_selections:
        if selection.selected_tool == "(none)":
            continue
        assert [c["tool"] for c in selection.candidates] == ["data_inspection", "python_analysis", "sql_analysis", "statistical_analysis", "visualization"]
        assert selection.relevance == max(c["relevance"] for c in selection.candidates)
        assert all("prior_expected_reliability" in c for c in selection.candidates)
        assert selection.next_objective
    assert [h["subtask"] for h in state.subtask_history][0] == "understand the data and its quality first"
    assert any(a.interpretation for a in state.completed_actions)  # e.g. "the check failed because duplicate rows ..."
    log_event = next(e for e in state.events if e.event_type.value == "TOOL_SELECTED")
    assert len(log_event.metadata["candidates"]) == 5

    updates = [e for e in state.events if e.event_type.value == "STATE_UPDATED"]
    assert len(updates) >= len(state.observations)  # one state update after every observation
    assert any(e.metadata.get("new_findings") for e in updates)


def test_without_verification_the_same_policy_returns_the_naive_wrong_answer(tasks, dirty_df):
    """The counterfactual: the reactive policy has no failed check to react to."""
    for task_id in ("T06", "T09", "T19"):
        task = tasks[task_id]
        state, _ = _run(task, dirty_df, careful=False, verification_enabled=False)
        assert _tools(state) == ["data_inspection", "python_analysis"]
        assert score_answer(task.ground_truth, state.final_answer).correct is False
        [stated] = extract_numbers(state.final_answer)
        assert stated.value == pytest.approx(task.metadata["naive_answer"], rel=1e-6)


# ---- no task-specific logic in the system under test ---------------------------------------------------------------


def test_production_code_has_no_task_specific_logic():
    root = Path(REPO_ROOT)
    offenders = []
    for folder in ("agent", "tools"):
        for path in (root / folder).glob("*.py"):
            text = path.read_text(encoding="utf-8")
            for pattern in (r"\bT\d{2}\b", r"task_id", r"dirty_sales", r"tasks\.json"):
                if re.search(pattern, text):
                    offenders.append((path.name, pattern))
    assert offenders == []
