"""Verification of python_analysis results against injected data-quality problems."""

from __future__ import annotations

import pandas as pd

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from agent.verifier import DuplicateSensitivityStrategy, SuspiciousOutputStrategy, Verifier
from tools.registry import ToolRegistry


def _dup_state() -> AnalysisState:
    df = pd.DataFrame({"region": ["N", "N", "S", "S"], "sales": [10.0, 10.0, 5.0, 7.0]})  # row 0 duplicated
    return AnalysisState(task="total sales", dataframe=df)


def _execute(state: AnalysisState, code: str):
    state.next_step()
    return ToolExecutor(ToolRegistry()).execute(state, "python_analysis", {"code": code})


def test_duplicate_sensitivity_flags_result_that_changes_without_duplicates():
    state = _dup_state()
    obs = _execute(state, "result = df['sales'].sum()")  # 32 with the duplicate, 22 without

    result = DuplicateSensitivityStrategy().check(state, obs)
    assert not result.passed
    assert result.method == "duplicate_sensitivity"
    assert result.evidence["n_duplicate_rows"] == 1
    assert "22" in result.evidence["without_duplicates"]


def test_duplicate_sensitivity_passes_when_code_handles_duplicates():
    state = _dup_state()
    obs = _execute(state, "result = df.drop_duplicates()['sales'].sum()")
    assert DuplicateSensitivityStrategy().check(state, obs).passed


def test_duplicate_sensitivity_passes_when_result_is_unaffected():
    state = _dup_state()
    obs = _execute(state, "result = df['sales'].max()")
    result = DuplicateSensitivityStrategy().check(state, obs)
    assert result.passed
    assert "unchanged" in result.reason


def test_duplicate_sensitivity_passes_on_clean_dataset(sample_state: AnalysisState):
    obs = _execute(sample_state, "result = df['sales'].sum()")
    assert DuplicateSensitivityStrategy().check(sample_state, obs).passed


def test_duplicate_check_is_part_of_the_default_verifier_and_can_be_disabled():
    state = _dup_state()
    obs = _execute(state, "result = df['sales'].sum()")

    assert not Verifier().verify(state, obs).passed
    assert Verifier(disabled={"duplicate_sensitivity"}).verify(state, obs).passed


def test_suspicious_output_flags_none_result(sample_state: AnalysisState):
    obs = _execute(sample_state, "result = None")
    result = SuspiciousOutputStrategy().check(sample_state, obs)
    assert not result.passed
    assert result.method == "suspicious_output"


def test_suspicious_output_flags_nan_scalar(sample_state: AnalysisState):
    obs = _execute(sample_state, "result = float('nan')")  # serialized as None
    assert not SuspiciousOutputStrategy().check(sample_state, obs).passed


def test_suspicious_output_flags_empty_dataframe(sample_state: AnalysisState):
    obs = _execute(sample_state, "result = df[df['sales'] > 1e9]")
    assert not SuspiciousOutputStrategy().check(sample_state, obs).passed


def test_suspicious_output_flags_series_with_missing_entries():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 2.0, None]})
    state = AnalysisState(task="t", dataframe=df)
    obs = _execute(state, "result = df.groupby('g')['v'].mean()")  # group b is NaN
    result = SuspiciousOutputStrategy().check(state, obs)
    assert not result.passed


def test_suspicious_output_allows_normal_results(sample_state: AnalysisState):
    obs = _execute(sample_state, "result = df.groupby('city')['sales'].sum()")
    assert SuspiciousOutputStrategy().check(sample_state, obs).passed


def test_duplicate_sensitivity_passes_when_the_call_says_duplicates_are_kept_on_purpose():
    state = _dup_state()
    state.next_step()
    obs = ToolExecutor(ToolRegistry()).execute(
        state, "python_analysis", {"code": "result = df['sales'].sum()", "keep_duplicates": True}
    )

    result = DuplicateSensitivityStrategy().check(state, obs)
    assert result.passed
    assert "counted on purpose" in result.reason
    # The decision and both values stay on record.
    assert result.evidence["keep_duplicates"] is True
    assert "32" in result.evidence["original"] and "22" in result.evidence["without_duplicates"]


def test_the_duplicate_failure_says_how_to_keep_duplicates_on_purpose():
    state = _dup_state()
    obs = _execute(state, "result = df['sales'].sum()")
    assert "keep_duplicates=true" in DuplicateSensitivityStrategy().check(state, obs).reason
