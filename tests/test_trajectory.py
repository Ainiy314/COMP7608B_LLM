"""Step trajectory (agent/trajectory.py): events + records aggregated into
user-understandable steps, and the analysis-state snapshot kept separate."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from agent.state import AnalysisState
from agent.trajectory import STEP_STATUSES, STEP_TYPES, analysis_state_snapshot, build_trajectory, final_answer_summary
from backend.api.schemas import AnalysisStateOut, TrajectoryStepOut
from evaluation.tasks import load_tasks
from tests.support.reactive_llm import ReactiveLLM
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT


@pytest.fixture(scope="module")
def dirty_df() -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / "data" / "dirty_sales.csv")


@pytest.fixture(scope="module")
def questions() -> dict[str, str]:
    return {t.task_id: t.question for t in load_tasks(REPO_ROOT / "data" / "tasks.json")}


def _reactive_run(question: str, df: pd.DataFrame, careful: bool) -> AnalysisState:
    return Agent(llm=ReactiveLLM(careful=careful), tools=ToolRegistry(), config=AgentConfig()).run(question, df.copy())


def _scripted_run(df: pd.DataFrame, responses: list[str], **config) -> AnalysisState:
    config.setdefault("task_understanding_enabled", False)
    return Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=AgentConfig(**config)).run("the task", df.copy())


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "selected_tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps: list[int] | None = None) -> str:
    return json.dumps({"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "done"})


# ---- structure and serialization ------------------------------------------------------------------


def test_careful_run_becomes_understanding_then_steps_then_final_answer(dirty_df, questions):
    steps = build_trajectory(_reactive_run(questions["T06"], dirty_df, careful=True))

    assert [(s.step_index, s.step_type, s.tool_name) for s in steps] == [
        (0, "task_understanding", None),
        (1, "tool_action", "data_inspection"),
        (2, "tool_action", "python_analysis"),
        (3, "final_answer", None),
    ]
    assert [s.title for s in steps] == ["Task Understanding", "Data Inspection", "Python Analysis", "Final Answer"]
    assert [s.step_id for s in steps] == ["step-0", "step-1", "step-2", "step-3"]
    assert all(s.status == "completed" for s in steps)


def test_every_step_serializes_to_json_and_validates_against_the_api_schema(dirty_df, questions):
    for careful in (True, False):
        for step in build_trajectory(_reactive_run(questions["T17"], dirty_df, careful)):
            payload = step.to_dict()
            json.dumps(payload)
            parsed = TrajectoryStepOut.model_validate(payload)
            assert parsed.step_type in STEP_TYPES and parsed.status in STEP_STATUSES


def test_tool_step_carries_the_decision_arguments_observation_and_state_update(dirty_df, questions):
    steps = build_trajectory(_reactive_run(questions["T06"], dirty_df, careful=True))
    inspection, computation = steps[1], steps[2]

    # decision: what was chosen, why, and how every candidate was evaluated
    assert inspection.selection["selected_tool"] == "data_inspection"
    assert inspection.selection["reason"] == "understand the data and its quality first"
    assert [c["tool"] for c in inspection.selection["candidates"]] == ["data_inspection", "python_analysis", "sql_analysis", "statistical_analysis", "visualization"]
    chosen = next(c for c in inspection.selection["candidates"] if c["tool"] == "data_inspection")
    assert chosen["relevance"] == 0.9 and "prior_expected_reliability" in chosen and chosen["capabilities"]
    assert inspection.subtask == "understand the data and its quality first"
    assert inspection.objective == questions["T06"]

    # what was passed in and what came back
    assert inspection.arguments == {"aspect": "overview"}
    assert "drop_duplicates" in computation.arguments["code"]
    assert inspection.observation["status"] == "success"
    assert "exact duplicate rows: 12" in inspection.observation["view"]
    assert computation.observation["view"].startswith("scalar = ")
    assert computation.latency_ms is not None and computation.latency_ms >= 0
    # the model's reading of a result arrives with its NEXT decision and is shown on the step it is about
    assert "duplicates" in inspection.observation["interpretation"] or inspection.observation["interpretation"] == ""

    # how the observation changed the analysis state
    kinds = {f["kind"] for f in inspection.state_update["new_findings"]}
    assert {"duplicates", "non_numeric_text", "outliers"} <= kinds
    assert inspection.state_update["intermediate_result_key"] == "step_1_data_inspection"
    assert inspection.state_update["action_recorded"] == {"tool": "data_inspection", "status": "success", "verification": "PASS"}
    assert computation.state_update["new_findings"] == []

    # verification
    assert computation.verification["status"] == "PASS" and computation.verification["scope"] == "step"


def test_final_answer_step_holds_the_answer_and_its_verification(dirty_df, questions):
    steps = build_trajectory(_reactive_run(questions["T19"], dirty_df, careful=True))
    final = steps[-1]

    assert final.step_type == "final_answer" and final.status == "completed"
    assert final.answer["text"].startswith("The answer is ")
    assert final.answer["verified"] is True and final.answer["accepted"] is True
    assert final.verification["scope"] == "final" and final.verification["status"] == "PASS"
    assert final.tool_name is None and final.arguments is None and final.observation is None


def test_task_understanding_step(dirty_df, questions):
    understanding = build_trajectory(_reactive_run(questions["T06"], dirty_df, careful=True))[0].understanding
    assert understanding["task"] == questions["T06"]
    assert understanding["objective"] == questions["T06"]
    assert understanding["llm_used"] is True and understanding["fallback"] is False
    assert understanding["expected_output"] == "a single number or name"


# ---- internal events aggregate into steps --------------------------------------------------------------


def test_internal_events_are_grouped_under_the_step_they_belong_to(dirty_df, questions):
    steps = build_trajectory(_reactive_run(questions["T06"], dirty_df, careful=True))

    assert [e["kind"] for e in steps[0].events] == ["task_understanding", "task_understanding"]
    assert [e["kind"] for e in steps[1].events] == [
        "tool_selection", "tool_execution", "observation", "state_update", "verification", "verification",
    ]
    assert [e["source_event"] for e in steps[1].events] == [
        "TOOL_SELECTED", "TOOL_STARTED", "TOOL_COMPLETED", "STATE_UPDATED", "VERIFICATION_STARTED", "VERIFICATION_COMPLETED",
    ]
    assert [e["kind"] for e in steps[3].events] == ["tool_selection", "verification", "verification", "final_answer"]
    assert steps[1].events[0]["label"] == "selected data_inspection"
    assert steps[3].events[0]["label"] == "proposed a final answer"
    assert steps[1].events[-1]["label"] == "verification PASS (execution_status+numeric_constraint)"


def test_every_recorded_event_appears_in_exactly_one_step(dirty_df, questions):
    for careful in (True, False):
        state = _reactive_run(questions["T17"], dirty_df, careful)
        steps = build_trajectory(state)
        assert sum(len(s.events) for s in steps) == len(state.events)


# ---- failure, verification failure, revision -----------------------------------------------------------------


def test_failed_tool_failed_verification_and_revision_are_distinct_statuses(dirty_df, questions):
    state = _reactive_run(questions["T17"], dirty_df, careful=False)
    steps = build_trajectory(state)

    assert [(s.tool_name, s.status) for s in steps[1:]] == [
        ("data_inspection", "completed"),
        ("statistical_analysis", "failed"),
        ("python_analysis", "unstable"),
        ("python_analysis", "completed"),
        (None, "completed"),
    ]
    failed = steps[2]
    assert "could not convert string to float" in failed.error
    assert failed.observation["status"] == "error" and failed.observation["view"].startswith("ERROR:")
    assert failed.verification["status"] == "FAIL" and failed.verification["method"] == "execution_status"
    assert failed.revision["action"] == "retry_with_corrected_arguments"

    rejected_result = steps[3]
    assert rejected_result.observation["status"] == "success" and rejected_result.error is None
    assert rejected_result.verification["method"] == "duplicate_sensitivity"
    assert (rejected_result.verification["status"], rejected_result.verification["outcome"]) == ("UNSTABLE", "unstable")
    assert rejected_result.verification["passed"] is False
    assert rejected_result.revision["action"] == "recompute_with_data_cleaning"
    # the data problem the failed check exposed is recorded as a finding on that step
    assert [f["kind"] for f in rejected_result.state_update["new_findings"]] == ["duplicates_affect_result"]

    assert steps[4].revision is None and steps[4].verification["status"] == "PASS"


def test_rejected_final_answer_is_its_own_step_followed_by_further_steps(dirty_df):
    total_quantity = int(dirty_df.drop_duplicates()["quantity"].sum())
    state = _scripted_run(
        dirty_df,
        [
            _call("data_inspection", aspect="overview"),
            _answer("Total sales are 9,999."),  # no tool produced 9,999 -> rejected
            _call("python_analysis", code="result = round(float(df.drop_duplicates()['quantity'].sum()), 1)"),
            _answer(f"The total quantity is {total_quantity:,}."),
        ],
        max_steps=6,
    )
    understanding, *steps = build_trajectory(state)
    assert understanding.understanding["llm_used"] is False  # disabled: the task is taken as given, and says so

    assert [(s.step_type, s.status) for s in steps] == [
        ("tool_action", "completed"),
        ("final_answer", "rejected"),
        ("tool_action", "completed"),
        ("final_answer", "completed"),
    ]
    rejected = steps[1]
    assert rejected.answer == {**rejected.answer, "text": "Total sales are 9,999.", "accepted": False, "verified": False}
    assert rejected.verification["scope"] == "final" and rejected.verification["status"] == "FAIL"
    assert rejected.revision["action"] in ("gather_supporting_evidence", "recompute_unsupported_values")
    assert [e["kind"] for e in rejected.events] == [
        "tool_selection", "verification", "verification", "revision",
    ]  # no final_answer event: nothing was returned


def test_max_steps_fallback_answer_is_a_separate_final_step_and_not_double_counted(dirty_df):
    state = _scripted_run(dirty_df, [_call("data_inspection", aspect="overview")], max_steps=2)
    steps = build_trajectory(state)[1:]  # [0] is the task-understanding step

    assert [(s.step_index, s.step_type, s.status) for s in steps] == [
        (1, "tool_action", "completed"),
        (2, "tool_action", "completed"),
        (3, "final_answer", "accepted_with_warning"),
    ]
    fallback = steps[-1]
    assert fallback.answer["origin"] == "max_steps" and "not verified" in fallback.answer["note"]
    assert [e["kind"] for e in fallback.events] == ["final_answer"]
    assert all(e["kind"] != "final_answer" for s in steps[:-1] for e in s.events)  # moved off the last decision step
    assert sum(len(s.events) for s in build_trajectory(state)) == len(state.events)
    assert final_answer_summary(state)["origin"] == "max_steps"


def test_answer_without_verification_is_completed_and_marked_unverified(dirty_df):
    state = _scripted_run(dirty_df, [_call("data_inspection", aspect="schema"), _answer("Done.")], verification_enabled=False)
    steps = build_trajectory(state)
    assert steps[-1].status == "completed" and steps[-1].answer["verified"] is None
    assert steps[-1].verification is None and steps[1].verification is None


def test_fixed_policy_run_shows_no_invented_candidate_evaluation(dirty_df):
    llm = MockLLM(["Best-effort answer with 12 rows."])
    agent = Agent(
        llm=llm, tools=ToolRegistry(),
        config=AgentConfig(tool_selection_mode="fixed", fixed_tool_sequence=["data_inspection"], task_understanding_enabled=False, verification_enabled=False),
    )
    steps = build_trajectory(agent.run("the task", dirty_df.copy()))

    tool_step = steps[1]
    assert tool_step.selection["reason"] == "fixed tool-selection policy"
    assert tool_step.selection["candidates"] == [] and tool_step.selection["confidence"] is None
    assert tool_step.subtask == ""


# ---- edge cases --------------------------------------------------------------------------------------------------


def test_a_state_with_no_run_has_an_empty_trajectory(sample_df):
    assert build_trajectory(AnalysisState(task="t", dataframe=sample_df)) == []


def test_artifact_paths_are_converted_by_the_given_function(sample_df, tmp_path):
    from tools.visualization import VisualizationTool

    registry = ToolRegistry()
    registry.register(VisualizationTool(output_dir=str(tmp_path)))
    responses = [_call("visualization", kind="histogram", x="sales"), _answer("Plotted.")]
    state = Agent(llm=MockLLM(responses), tools=registry, config=AgentConfig(task_understanding_enabled=False)).run("plot", sample_df.copy())

    plain = build_trajectory(state)[1].observation["artifacts"]
    linked = build_trajectory(state, artifact_url=lambda p: "/artifacts/" + p.replace("\\", "/").split("/")[-1])[1].observation["artifacts"]
    assert len(plain) == 1 and plain[0].endswith(".png")
    assert linked[0].startswith("/artifacts/histogram_") and linked[0].endswith(".png")


# ---- the analysis state is exported separately from the trajectory ----------------------------------------------------


def test_analysis_state_snapshot_is_working_memory_not_a_step_log(dirty_df, questions):
    state = _reactive_run(questions["T17"], dirty_df, careful=False)
    snapshot = analysis_state_snapshot(state)

    json.dumps(snapshot)
    AnalysisStateOut.model_validate(snapshot)
    assert snapshot["original_task"] == questions["T17"]
    assert snapshot["current_objective"] == questions["T17"]
    assert snapshot["current_subtask"] and snapshot["subtask_history"]
    assert {f["kind"] for f in snapshot["data_quality_findings"]} >= {"duplicates", "non_numeric_text", "duplicates_affect_result"}
    assert [a["tool"] for a in snapshot["completed_actions"]] == ["data_inspection", "statistical_analysis", "python_analysis", "python_analysis"]
    # Only the tool error is a failed action; the unstable result is not.
    assert [(a["tool"], a["status"], a["verification"]) for a in snapshot["failed_actions"]] == [
        ("statistical_analysis", "error", "FAIL"),
    ]
    assert [a["verification"] for a in snapshot["completed_actions"]] == ["PASS", "FAIL", "UNSTABLE", "PASS"]
    assert snapshot["verification_status"]["last_step_check"] == "PASS"
    assert snapshot["verification_status"]["open_failures"] == []
    assert [r["action"] for r in snapshot["revision_history"]] == ["retry_with_corrected_arguments", "recompute_with_data_cleaning"]
    assert snapshot["counts"] == {
        "steps": 5, "tool_calls": 4, "revisions": 2, "tool_error_retries": 1, "check_revisions": 1,
        "findings": len(snapshot["data_quality_findings"]),
    }
    assert snapshot["dataset"]["n_rows"] == 235
    # working memory, not a log: none of the trajectory's per-step structure is in it
    assert "trajectory" not in snapshot and "events" not in snapshot and "selection" not in snapshot


def test_analysis_state_snapshot_does_not_expose_prompts_or_the_dataframe(dirty_df, questions):
    state = _reactive_run(questions["T06"], dirty_df, careful=True)
    text = json.dumps(analysis_state_snapshot(state)) + json.dumps([s.to_dict() for s in build_trajectory(state)])
    for forbidden in ("AVAILABLE TOOLS", "CURRENT ANALYSIS STATE", "You are the tool-selection component", "ORD00070"):
        assert forbidden not in text


def test_final_answer_summary_counts_rejected_attempts(dirty_df):
    state = _scripted_run(
        dirty_df,
        [_call("data_inspection", aspect="overview"), _answer("Total sales are 9,999."), _call("data_inspection", aspect="schema"), _answer("There are 235 rows.", [1])],
        max_steps=6,
    )
    summary = final_answer_summary(state)
    assert summary["text"] == "There are 235 rows."
    assert summary["n_attempts"] == 2 and summary["n_rejected"] == 1 and summary["verified"] is True
