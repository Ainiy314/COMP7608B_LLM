"""Round 4: verification as a tool the agent chooses (``tools/verification.py``),
the one pre-answer review and the reliability flag (``agent/coverage.py``).

What these tests pin down:

* the tool computes evidence and never changes the working dataset;
* a system without the switch has no verification anywhere in what the model
  sees (no tool, no instruction, no ``check_of``) -- B3 as the proposal defines it;
* the review shows facts once and lets the agent choose; an answer that quotes
  the alternative result of a sensitivity run is traced to the step it examined.
"""

from __future__ import annotations

import json

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.coverage import FLAG_NO_FINDINGS, FLAG_SENSITIVE, FLAG_UNVERIFIED, reliability_flag, review_facts
from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.selector import _SELECTION_SYSTEM_PROMPT
from agent.state import AnalysisState
from agent.state_update import update_after_observation
from agent.state_view import render_state_for_llm
from tools.registry import ToolRegistry
from tools.verification import VerificationTool

MEAN_CODE = "result = float(df.loc[df['workingday'] == 1, 'cnt'].mean())"


def _rentals() -> pd.DataFrame:
    cnt = [10.0, 12.0, 11.0, 13.0, 9.0, 12.0, 10.0, 11.0, 99999.0, 12.0, 10.0, 11.0]
    return pd.DataFrame({"workingday": [1, 0] * 6, "cnt": cnt, "temp": [0.01 * i for i in range(12)]})


def _with_tool() -> ToolRegistry:
    base = ToolRegistry()
    return ToolRegistry([base.get(n) for n in base.names()] + [VerificationTool()])


def _state() -> AnalysisState:
    df = _rentals()
    return AnalysisState(task="Mean cnt on working days?", dataframe=df, initial_dataframe=df.copy(), dataset_info={})


def _step(state: AnalysisState, tool_name: str, **arguments):
    state.next_step()
    obs = ToolExecutor(_with_tool()).execute(state, tool_name, arguments)
    update_after_observation(state, obs)
    return obs


# ---- the tool ---------------------------------------------------------------


def test_sensitivity_replays_the_step_on_the_treated_data_and_reports_both_results():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    original = _step(state, "python_analysis", code=MEAN_CODE)
    check = _step(state, "verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt")
    assert check.status.value == "success"
    assert check.data["changed"] is True and check.data["rows_removed"] == 1
    assert check.data["original"] == original.data["value"]
    assert check.data["alternative"] == 10.0
    assert "CHANGED" in check.summary or "changes" in check.summary


def test_a_treatment_that_removes_nothing_reports_an_unchanged_result():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    check = _step(state, "verification", mode="sensitivity", step=1, treatment="drop_duplicates")
    assert check.data["changed"] is False and check.data["rows_removed"] == 0


def test_keep_range_uses_the_range_the_agent_states():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    check = _step(state, "verification", mode="sensitivity", step=1, treatment="keep_range", column="cnt", low=0, high=1000)
    assert check.data["changed"] is True and check.data["rows_removed"] == 1


def test_range_check_counts_values_outside_the_stated_range():
    state = _state()
    check = _step(state, "verification", mode="range_check", column="cnt", low=0, high=1000)
    assert check.data["n_outside"] == 1 and check.data["examples"] == ["99999"]


def test_recompute_compares_a_second_tool_with_the_earlier_step():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    agree = _step(
        state, "verification", mode="recompute", step=1, tool="sql_analysis",
        arguments={"query": "SELECT AVG(cnt) FROM data WHERE workingday = 1"},
    )
    assert agree.data["agree"] is True
    disagree = _step(
        state, "verification", mode="recompute", step=1, tool="sql_analysis",
        arguments={"query": "SELECT AVG(cnt) FROM data WHERE workingday = 0"},
    )
    assert disagree.data["agree"] is False


def test_the_tool_never_changes_the_working_dataset():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    before = state.dataframe.copy()
    _step(state, "verification", mode="sensitivity", step=1, treatment="exclude_outliers", column="cnt")
    pd.testing.assert_frame_equal(state.dataframe, before)
    assert state.working_frame_changes == []


def test_bad_arguments_are_tool_errors_not_crashes():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    for arguments in (
        {"mode": "sensitivity", "step": 9, "treatment": "drop_duplicates"},
        {"mode": "sensitivity", "step": 1, "treatment": "drop_everything"},
        {"mode": "sensitivity", "step": 1, "treatment": "exclude_outliers", "column": "nope"},
        {"mode": "range_check", "column": "cnt", "low": 5, "high": 1},
        {"mode": "recompute", "step": 1, "tool": "visualization", "arguments": {"kind": "bar"}},
        {"mode": "guess"},
    ):
        assert _step(state, "verification", **arguments).status.value == "error", arguments


# ---- B3 sees no verification ------------------------------------------------


def test_the_shared_prompt_and_tool_cards_carry_no_verification_instruction():
    assert "check_of" not in _SELECTION_SYSTEM_PROMPT
    cards = json.dumps(ToolRegistry().specs_as_dicts())
    assert "check_of" not in cards and "independent check" not in cards
    assert "verification" not in ToolRegistry().names()


def test_only_a_system_with_the_switch_has_the_tool_and_a_shared_registry_is_not_changed():
    shared = ToolRegistry()
    with_tool = Agent(llm=MockLLM(["{}"]), tools=shared, config=AgentConfig(verification_tool_enabled=True))
    without = Agent(llm=MockLLM(["{}"]), tools=shared, config=AgentConfig())
    assert "verification" in with_tool.tools.names()
    assert "verification" not in shared.names() and "verification" not in without.tools.names()


# ---- review and reliability flag -------------------------------------------


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps) -> str:
    return json.dumps({"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "ready"})


def _round4(responses: list[str]) -> AnalysisState:
    config = AgentConfig(
        task_understanding_enabled=False,
        verification_tool_enabled=True,
        answer_review_enabled=True,
        answer_checks_blocking=False,
        disabled_verification_checks=["duplicate_sensitivity"],
    )
    return Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=config).run("Mean cnt on working days?", _rentals())


def test_the_review_holds_the_first_answer_once_and_the_agent_then_chooses_the_alternative():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"Mean {with_outlier}.\nFINAL_ANSWER: {with_outlier}", [2]),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer("Without the 99999 outlier the mean is 10.0.\nFINAL_ANSWER: 10.0", [4]),
    ])
    attempts = state.answer_attempts
    assert [(a.origin, a.accepted) for a in attempts] == [("review", False), ("selector", True)]
    assert "'cnt'" in state.review_note and state.answer_reviewed
    assert state.final_answer.endswith("10.0")
    # the answer quotes the verification step; the flag traces it to step 2 and knows the result depends on the choice
    assert state.reliability["flag"] == FLAG_SENSITIVE
    assert state.reliability["facts"]["chain"] == [2]


def test_the_review_never_holds_twice():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    text = f"Mean {with_outlier}.\nFINAL_ANSWER: {with_outlier}"
    state = _round4([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(text, [2]),
        _answer(text, [2]),
    ])
    assert [a.accepted for a in state.answer_attempts] == [False, True]
    assert state.reliability["flag"] == FLAG_UNVERIFIED and state.reliability["for_review"]


def test_the_held_answer_and_the_facts_are_shown_in_the_state():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code=MEAN_CODE)
    facts = review_facts(state, [2])
    assert [u["column"] for u in facts["unverified"]] == ["cnt"]
    from agent.coverage import review_text

    state.review_note = review_text(facts)
    state.record_answer_attempt("x", verified=None, accepted=False, origin="review")
    assert "ANSWER HELD ONCE FOR REVIEW" in render_state_for_llm(state)


def test_without_findings_there_is_no_review_and_the_flag_says_so():
    clean = pd.DataFrame({"workingday": [1, 0, 1, 0], "cnt": [10.0, 11.0, 12.0, 13.0]})
    config = AgentConfig(task_understanding_enabled=False, verification_tool_enabled=True, answer_review_enabled=True,
                         answer_checks_blocking=False)
    agent = Agent(llm=MockLLM([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer("FINAL_ANSWER: 11.0", [2]),
    ]), tools=ToolRegistry(), config=config)
    state = agent.run("Mean cnt on working days?", clean)
    assert [a.accepted for a in state.answer_attempts] == [True]
    assert state.reliability["flag"] == FLAG_NO_FINDINGS


def test_every_system_gets_a_reliability_flag_even_without_verification():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    agent = Agent(llm=MockLLM([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
    ]), tools=ToolRegistry(), config=AgentConfig(task_understanding_enabled=False, verification_enabled=False,
                                                 revision_enabled=False))
    state = agent.run("Mean cnt on working days?", _rentals())
    assert state.reliability["flag"] == FLAG_UNVERIFIED
    assert reliability_flag(state, [])["flag"] == "source_unknown"


def test_without_an_inspection_the_review_establishes_the_findings_itself():
    # v4 smoke trial: 4 of 12 runs never inspected; U28 was wrong and unflagged.
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    assert state.findings == []
    facts = review_facts(state, [1])
    assert [u["column"] for u in facts["unverified"]] == ["cnt"]
    assert reliability_flag(state, [1])["flag"] == FLAG_UNVERIFIED
    assert state.findings == []  # facts only; the agent's state is not changed


# ---- A: facts about removed values; B: the independent reviewer -------------

from agent.reviewer import ALTERNATIVE, ORIGINAL, CandidateReviewer, analyst_choice  # noqa: E402


def test_sensitivity_reports_the_removed_values_next_to_the_kept_ones():
    state = _state()
    _step(state, "python_analysis", code=MEAN_CODE)
    check = _step(state, "verification", mode="sensitivity", step=1, treatment="exclude_outliers", column="cnt")
    removed = check.data["removed_values"]
    assert removed["examples"] == ["99999.0"] and removed["kept_max"] == 13.0
    assert removed["largest_removed_over_kept_max"] > 7000
    assert "removed values" in VerificationTool().describe_result(check.data, 2000)


def _sensitive_state():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code=MEAN_CODE)
    check = _step(state, "verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt")
    return state, check


def test_the_reviewer_sees_the_task_both_results_and_the_facts_but_not_the_analysts_reasoning():
    state, check = _sensitive_state()
    state.annotate_last_action("MY SECRET REASONING: keep the raw data")
    prompt = CandidateReviewer.build_prompt(state, check)
    assert state.task in prompt and "RESULT A" in prompt and "RESULT B" in prompt and "99999" in prompt
    assert "SECRET" not in prompt and "original" not in prompt.lower()


def test_analyst_choice_is_read_from_sources_then_from_the_final_line():
    _, check = _sensitive_state()
    assert analyst_choice("x", [3], check) == ALTERNATIVE
    assert analyst_choice("x", [2], check) == ORIGINAL
    assert analyst_choice("FINAL_ANSWER: 10.0", [], check) == ALTERNATIVE


def _round4_reviewed(responses: list[str]) -> AnalysisState:
    config = AgentConfig(
        task_understanding_enabled=False, verification_tool_enabled=True, answer_review_enabled=True,
        candidate_review_enabled=True, answer_checks_blocking=False, disabled_verification_checks=["duplicate_sensitivity"],
    )
    return Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=config).run("Mean cnt on working days?", _rentals())


def test_a_disagreeing_reviewer_holds_the_answer_once_and_the_analyst_decides():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_reviewed([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),                 # analyst keeps the as-computed value
        json.dumps({"choice": "B", "reason": "99999 is not a possible hourly count"}),  # reviewer
        _answer("FINAL_ANSWER: 10.0", [3]),                             # analyst switches
    ])
    review = state.candidate_review
    assert review["choice"] == ALTERNATIVE and review["analyst_choice"] == ORIGINAL and not review["agrees"]
    assert [(a.origin, a.accepted) for a in state.answer_attempts] == [("candidate_review", False), ("selector", True)]
    assert state.final_answer.endswith("10.0")


def test_an_agreeing_reviewer_does_not_hold_and_a_broken_review_never_crashes():
    state = _round4_reviewed([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer("FINAL_ANSWER: 10.0", [3]),
        json.dumps({"choice": "B", "reason": "same"}),
    ])
    assert state.candidate_review["agrees"] and [a.accepted for a in state.answer_attempts] == [True]
    broken = _round4_reviewed([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer("FINAL_ANSWER: 10.0", [3]),
        json.dumps({"choice": "maybe"}),
    ])
    assert broken.candidate_review["status"] == "error" and broken.answer_attempts[-1].accepted


def test_the_final_line_decides_the_analysts_choice_even_when_both_steps_are_cited():
    # round-4 trial, U14: sources [2, 3] but FINAL_ANSWER was the as-computed value
    _, check = _sensitive_state()
    original = check.data["original"]
    assert analyst_choice(f"outlier-free is better ... FINAL_ANSWER: {original}", [2, 3], check) == ORIGINAL
    assert analyst_choice("FINAL_ANSWER: retired", [2, 3], check) is None


def test_an_inspection_of_one_aspect_does_not_stop_the_review_from_finding_outliers():
    # round-4 trial, U13: the agent inspected only missing values
    state = _state()
    _step(state, "data_inspection", aspect="missing", columns=["cnt"])
    _step(state, "python_analysis", code=MEAN_CODE)
    assert [u["column"] for u in review_facts(state, [2])["unverified"]] == ["cnt"]


# ---- C: the review runs the sensitivity itself ------------------------------


def _round4_c(responses: list[str], reviewer: bool, df: pd.DataFrame | None = None) -> AnalysisState:
    config = AgentConfig(
        task_understanding_enabled=False, verification_tool_enabled=True, answer_review_enabled=True,
        review_auto_sensitivity=True, candidate_review_enabled=reviewer, answer_checks_blocking=False,
        disabled_verification_checks=["duplicate_sensitivity"],
    )
    agent = Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=config)
    return agent.run("Mean cnt on working days?", _rentals() if df is None else df)


def test_c_runs_the_sensitivity_as_a_visible_review_step_and_shows_both_candidates():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
        _answer("FINAL_ANSWER: 10.0", [4]),
    ], reviewer=False)
    auto = [o for o in state.observations if o.tool_input.get("initiated_by") == "review"]
    assert len(auto) == 1 and auto[0].data["changed"] and auto[0].tool_input["treatment"] == "exclude_outliers"
    assert [(a.origin, a.accepted) for a in state.answer_attempts] == [("review", False), ("selector", True)]
    assert "changes" in state.review_note
    assert state.final_answer.endswith("10.0") and state.reliability["flag"] == FLAG_SENSITIVE


def test_c_does_not_hold_when_the_systems_check_shows_no_change():
    df = _rentals()
    df.loc[1, "cnt"] = None  # a blank on a non-working day; the outlier row removed:
    df = df.drop(index=8).reset_index(drop=True)
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer("FINAL_ANSWER: 10.0", [2]),
    ], reviewer=False, df=df)
    assert [o.tool_input.get("treatment") for o in state.observations if o.tool_input.get("initiated_by") == "review"] == ["drop_missing"]
    assert [a.accepted for a in state.answer_attempts] == [True]


def test_c_with_the_reviewer_reviews_at_once_and_records_the_analysts_final_choice():
    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
        json.dumps({"choice": "B", "reason": "99999 is not a possible hourly count"}),
        _answer("FINAL_ANSWER: 10.0", [4]),
    ], reviewer=True)
    review = state.candidate_review
    assert review["choice"] == ALTERNATIVE and review["analyst_choice"] == ORIGINAL
    assert review["final_analyst_choice"] == ALTERNATIVE
    assert "INDEPENDENT REVIEW" in render_state_for_llm(state)
    assert [a.accepted for a in state.answer_attempts] == [False, True]


# ---- what the web page receives -------------------------------------------


def test_a_round4_run_shows_system_steps_and_the_held_answer_in_the_api_trajectory():
    from agent.trajectory import build_trajectory, final_answer_summary
    from backend.api.schemas import FinalAnswerOut, TrajectoryStepOut

    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
        json.dumps({"choice": "B", "reason": "99999 is not a possible hourly count"}),
        _answer("FINAL_ANSWER: 10.0", [4]),
    ], reviewer=True)
    steps = [TrajectoryStepOut(**s.to_dict()) for s in build_trajectory(state) if s.step_type != "task_understanding"]
    kinds = [(s.step_index, s.step_type, s.tool_name, s.status) for s in steps]
    assert kinds == [
        (1, "tool_action", "data_inspection", "completed"),
        (2, "tool_action", "python_analysis", "completed"),
        (3, "final_answer", None, "rejected"),
        (4, "tool_action", "verification", "completed"),
        (5, "final_answer", None, "completed"),
    ]
    system_step = steps[3]
    assert system_step.selection.initiated_by == "system" and steps[1].selection.initiated_by == "agent"
    held = steps[2].answer
    assert held.origin == "review" and not held.accepted and "pre-answer review" in held.note
    summary = FinalAnswerOut(**final_answer_summary(state))
    assert summary.reliability["flag"] == FLAG_SENSITIVE
    assert summary.candidate_review["choice"] == ALTERNATIVE and "cnt" in summary.review_note


def test_the_web_ui_offers_the_round4_systems_and_runs_the_proposed_one_by_default(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.main import app

    monkeypatch.delenv("EXPERIMENT_CONFIG", raising=False)
    client = TestClient(app)
    systems = client.get("/api/systems").json()
    names = [s["name"] for s in systems["systems"]]
    assert names[-1] == systems["default"] == "full_system_v5"
    assert "dynamic_no_verification" in names and "full_system" not in names
    response = client.post("/api/analyze", json={"task": "What is the mean of sales?", "dataset": {"kind": "sample"}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["system"] == "full_system_v5"
    assert "reliability" in body["answer"]


def test_b3_as_the_round4_experiment_builds_it_has_no_verification_of_any_kind():
    # formal-v2's B3 cross-checked in 80/120 runs because the shared prompt told it to.
    from agent.selector import _SELECTION_SYSTEM_PROMPT
    from evaluation.runner import build_system, load_experiment_config

    config = load_experiment_config("configs/experiment_v4.json")
    b3 = build_system(next(s for s in config.systems if s.name == "dynamic_no_verification"), config, MockLLM(["{}"]))
    assert "verification" not in b3.tools.names()
    assert not b3.config.verification_enabled and not b3.config.answer_review_enabled
    seen = (_SELECTION_SYSTEM_PROMPT + json.dumps(b3.tools.specs_as_dicts())).lower()
    # No instruction to verify and no verification capability. The prompt may still say how to read the
    # (always empty) verification status and react to a failure; B3 never has one (REQUIREMENT_AUDIT.md section 6).
    for phrase in ("check_of", "cross-check", "independent check", "recompute", "fails verification", "verification tool"):
        assert phrase not in seen, phrase
    b4 = build_system(next(s for s in config.systems if s.name == "full_system_v4_auto"), config, MockLLM(["{}"]))
    assert "verification" in b4.tools.names() and b4.config.review_auto_sensitivity


def test_a_system_step_has_its_own_title_and_objective():
    from agent.trajectory import build_trajectory

    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
        _answer("FINAL_ANSWER: 10.0", [4]),
    ], reviewer=False)
    step = next(s for s in build_trajectory(state) if s.tool_name == "verification")
    assert step.title == "Verification"
    assert step.subtask == "Pre-answer review: re-run step 2 with exclude_outliers(cnt) to see whether the answer depends on it"


def test_round4_answer_checks_are_marked_recorded_only_for_the_page():
    from agent.trajectory import build_trajectory
    from backend.api import service

    with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    state = _round4_c([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _answer(f"FINAL_ANSWER: {with_outlier}", [2]),
        _answer("FINAL_ANSWER: 10.0", [4]),
    ], reviewer=False)
    finals = [s for s in build_trajectory(state) if s.step_type == "final_answer" and s.verification]
    assert finals and all(s.verification["blocking"] is False for s in finals)
    # a run saved before the field existed gets it from its system's config when it is opened
    old = {"system": "full_system_v4_auto", "trajectory": [{"verification": {"scope": "final"}}, {"verification": {"scope": "step"}}]}
    service._mark_answer_check_blocking(old)
    assert old["trajectory"][0]["verification"]["blocking"] is False and "blocking" not in old["trajectory"][1]["verification"]
    formal_v2 = {"system": "full_system", "trajectory": [{"verification": {"scope": "final"}}]}
    service._mark_answer_check_blocking(formal_v2)
    assert formal_v2["trajectory"][0]["verification"]["blocking"] is True


def test_a_held_answer_is_not_shown_to_the_agent_as_rejected_by_a_check():
    # formal-v4: the held answer carried a recorded-only answer-check failure and the state said
    # "REJECTED FINAL ANSWER (failed verification)"; 7 of 37 held runs then fixed citations instead of the data.
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code=MEAN_CODE)
    state.review_note = "  - column 'cnt' (outliers) is used by step(s) [2]; no verification step has examined it"
    state.record_answer_attempt("FINAL_ANSWER: 16674.8", verified=None, accepted=False, origin="review", outcome="failure")
    view = render_state_for_llm(state)
    assert "REJECTED FINAL ANSWER" not in view and "rejected final answers" not in view
    assert "ANSWER HELD ONCE FOR REVIEW" in view
    # a real rejection (rounds 1-3, answer checks blocking) is still shown
    state.record_answer_attempt("FINAL_ANSWER: 1", verified=None, accepted=False, origin="selector", outcome="failure")
    view = render_state_for_llm(state)
    assert "REJECTED FINAL ANSWER (failed verification): 'FINAL_ANSWER: 1'" in view and "rejected final answers=1" in view


# ---- round 5: the data-handling instruction ablation -------------------------


def test_the_ablation_removes_exactly_the_data_handling_instruction_and_adds_nothing():
    from agent.selector import (
        _SELECTION_SYSTEM_PROMPT,
        _SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING,
        DATA_HANDLING_INSTRUCTION,
        ToolSelector,
    )

    assert "the way the task specifies" in DATA_HANDLING_INSTRUCTION
    assert DATA_HANDLING_INSTRUCTION not in _SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING
    assert _SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING == _SELECTION_SYSTEM_PROMPT.replace(DATA_HANDLING_INSTRUCTION, "")
    assert ToolSelector(MockLLM(["{}"]), ToolRegistry()).system_prompt == _SELECTION_SYSTEM_PROMPT  # default unchanged
    off = Agent(llm=MockLLM(["{}"]), tools=ToolRegistry(), config=AgentConfig(data_handling_instruction=False))
    assert off.selector.system_prompt == _SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING


def test_the_ablation_also_removes_the_findings_header_instruction():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    assert "decide from the task whether each needs handling" in render_state_for_llm(state)
    state.data_handling_instruction = False
    view = render_state_for_llm(state)
    assert "DATA-QUALITY FINDINGS (facts established so far):" in view and "decide from the task" not in view
