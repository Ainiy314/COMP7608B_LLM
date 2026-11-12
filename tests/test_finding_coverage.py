"""A7 finding coverage (RELIABILITY.md 6.3, ``agent/coverage.py``).

The case it was built for (formal-v2, U13/U14): data_inspection reports an
injected outlier at step 1, the agent computes on the column anyway, and no
check ever asks about it. A7 rejects such an answer as unstable until the
model states how the flagged column was handled. It is opt-in: with the
switch off nothing changes, so the formal-v2 systems behave as before.
"""

from __future__ import annotations

import json

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.coverage import CHECK_NAME, FindingCoverageCheck, normalize_data_handling
from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.state import OUTCOME_PASS, OUTCOME_PASS_DISCLOSED, OUTCOME_UNABLE, OUTCOME_UNSTABLE, AnalysisState
from agent.state_update import update_after_observation
from agent.verifier import Verifier
from tools.registry import ToolRegistry

ANSWER_CODE = "result = float(df.loc[df['workingday'] == 1, 'cnt'].mean())"


def _rentals() -> pd.DataFrame:
    cnt = [10.0, 12.0, 11.0, 13.0, 9.0, 12.0, 10.0, 11.0, 99999.0, 12.0, 10.0, 11.0]
    return pd.DataFrame(
        {"workingday": [1, 0] * 6, "cnt": cnt, "temp": [0.01 * i for i in range(12)]}
    )


def _state(df: pd.DataFrame | None = None) -> AnalysisState:
    return AnalysisState(task="Mean cnt on working days?", dataframe=_rentals() if df is None else df, dataset_info={})


def _step(state: AnalysisState, tool: str, **arguments):
    """Execute one call and update the state the way the agent does."""
    state.next_step()
    observation = ToolExecutor(ToolRegistry()).execute(state, tool, arguments)
    update_after_observation(state, observation)
    check = Verifier().verify(state, observation)
    state.record_verification(
        check.passed, check.reason, check.method, check.evidence, check.confidence, outcome=check.outcome, issues=check.issues
    )
    return observation


def _inspected_and_computed() -> tuple[AnalysisState, str]:
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    obs = _step(state, "python_analysis", code=ANSWER_CODE)
    return state, f"The mean is {obs.data["value"]}."


def _coverage(state: AnalysisState, sources: list[int], handling=None):
    return FindingCoverageCheck().check(state, sources, normalize_data_handling(handling))


def test_the_inspection_reports_the_outlier_as_a_finding_on_its_column():
    state, _ = _inspected_and_computed()
    assert any(f.kind == "outliers" and f.column == "cnt" and f.source == "inspection" for f in state.findings)


def test_a_flagged_column_used_without_a_statement_is_unstable():
    state, _ = _inspected_and_computed()
    result = _coverage(state, [2])
    assert result.outcome == OUTCOME_UNSTABLE and not result.passed
    assert "'cnt'" in result.reason and '"data_handling"' in result.reason
    assert [u["column"] for u in result.evidence["uncovered"]] == ["cnt"]
    assert result.evidence["uncovered"][0]["used_in_steps"] == [2]


def test_a_statement_for_the_column_passes_as_a_disclosed_choice():
    state, _ = _inspected_and_computed()
    handling = [{"column": "CNT", "issue": "outliers", "handling": "kept: the task asks for all hours"}]
    result = _coverage(state, [2], handling)
    assert result.outcome == OUTCOME_PASS_DISCLOSED and result.passed
    assert "kept: the task asks for all hours" in result.reason
    assert result.evidence["uncovered"] == []


def test_a_statement_about_another_column_does_not_cover():
    state, _ = _inspected_and_computed()
    result = _coverage(state, [2], [{"column": "temp", "handling": "unchanged"}])
    assert result.outcome == OUTCOME_UNSTABLE


def test_a_flagged_column_the_chain_does_not_use_is_a_plain_pass():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code="result = float(df['temp'].mean())")
    result = _coverage(state, [2])
    assert result.outcome == OUTCOME_PASS


def test_a_structured_tool_that_names_the_column_counts_as_a_use():
    state = _state()
    _step(state, "data_inspection", aspect="quality")
    _step(state, "statistical_analysis", test="describe_ci", columns=["cnt"])
    assert _coverage(state, [2]).outcome == OUTCOME_UNSTABLE


def test_a_column_name_inside_a_longer_identifier_is_not_a_use():
    df = _rentals().rename(columns={"temp": "cnt_total"})
    state = _state(df)
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code="result = float(df['cnt_total'].mean())")
    assert _coverage(state, [2]).outcome == OUTCOME_PASS


def test_an_undetermined_source_is_unable_to_check_and_does_not_block():
    state, _ = _inspected_and_computed()
    assert _coverage(state, []).outcome == OUTCOME_UNABLE


def test_without_inspection_findings_it_is_a_plain_pass():
    state = _state()
    _step(state, "python_analysis", code=ANSWER_CODE)
    assert _coverage(state, [1]).outcome == OUTCOME_PASS


def test_whole_row_duplicates_are_left_to_the_duplicate_check():
    df = pd.DataFrame({"g": ["a", "b", "a", "a"], "v": [1.0, 2.0, 1.0, 3.0]})
    state = _state(df)
    _step(state, "data_inspection", aspect="quality")
    _step(state, "python_analysis", code="result = float(df['v'].mean())")
    assert any(f.kind == "duplicates" for f in state.findings)
    assert _coverage(state, [2]).outcome == OUTCOME_PASS


def test_normalize_data_handling_is_lenient():
    assert normalize_data_handling(None) is None
    assert normalize_data_handling("excluded outliers") is None
    assert normalize_data_handling([{"column": "cnt"}]) is None  # no handling statement
    single = normalize_data_handling({"column": " cnt ", "handling": " dropped 99999 "})
    assert single == [{"column": "cnt", "issue": "", "handling": "dropped 99999"}]


def test_the_check_is_off_unless_switched_on():
    state, answer = _inspected_and_computed()
    off = Verifier().verify_final(state, answer, [2])
    assert CHECK_NAME not in off.method and all(i["method"] != CHECK_NAME for i in off.issues)
    on = Verifier(finding_coverage=True).verify_final(state, answer, [2])
    assert on.outcome == OUTCOME_UNSTABLE and on.method == CHECK_NAME
    stated = Verifier(finding_coverage=True).verify_final(
        state, answer, [2], None, [{"column": "cnt", "handling": "kept"}]
    )
    assert stated.outcome == OUTCOME_PASS_DISCLOSED


def _call(tool: str, **arguments) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments, "reason": f"use {tool}"})


def _answer(text: str, source_steps, data_handling=None) -> str:
    payload = {"action": "final_answer", "final_answer": text, "source_steps": source_steps, "reason": "ready"}
    if data_handling is not None:
        payload["data_handling"] = data_handling
    return json.dumps(payload)


def _run(finding_coverage: bool, responses: list[str]) -> AnalysisState:
    config = AgentConfig(task_understanding_enabled=False, finding_coverage_enabled=finding_coverage)
    agent = Agent(llm=MockLLM(responses), tools=ToolRegistry(), config=config)
    return agent.run("Mean cnt on working days?", _rentals())


def test_the_agent_rejects_the_silent_answer_and_accepts_it_once_handling_is_stated():
    mean_with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    text = f"The mean is {mean_with_outlier}.\nFINAL_ANSWER: {mean_with_outlier}"
    responses = [
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=ANSWER_CODE),
        _answer(text, [2]),
        _answer(text, [2], [{"column": "cnt", "issue": "outliers", "handling": "kept the 99999 value"}]),
    ]
    state = _run(True, responses)
    attempts = state.answer_attempts
    assert [a.accepted for a in attempts] == [False, True]
    assert attempts[0].outcome == OUTCOME_UNSTABLE and "data_handling" in attempts[0].verification_reason
    assert attempts[1].outcome == OUTCOME_PASS_DISCLOSED
    assert any("finding_coverage" in r.trigger_reason or "data_handling" in r.trigger_reason for r in state.revisions)


def test_with_the_switch_off_the_same_run_is_accepted_at_once():
    mean_with_outlier = float(_rentals().loc[lambda d: d["workingday"] == 1, "cnt"].mean())
    text = f"The mean is {mean_with_outlier}.\nFINAL_ANSWER: {mean_with_outlier}"
    responses = [
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=ANSWER_CODE),
        _answer(text, [2]),
    ]
    state = _run(False, responses)
    assert [a.accepted for a in state.answer_attempts] == [True]


def test_a_statement_written_into_the_answer_text_is_read_as_well():
    # The first A7 trial: the model put the list into the answer text, A7 never saw it.
    from agent.coverage import data_handling_from_text

    text = 'p = 0.7313. data_handling: [{"column": "cnt", "issue": "outlier", "handling": "retained"}] FINAL_ANSWER: 0.7313'
    assert data_handling_from_text(text) == [{"column": "cnt", "issue": "outlier", "handling": "retained"}]
    assert data_handling_from_text("no list here; data_handling: [not json]") is None


def test_the_rejection_asks_for_a_json_key_not_answer_text():
    state, _ = _inspected_and_computed()
    assert "not inside the answer text" in _coverage(state, [2]).reason
