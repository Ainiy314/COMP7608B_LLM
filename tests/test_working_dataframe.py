"""The shared working dataset: a cleaning step changes what every later tool reads.

Before this existed, ``python_analysis`` could only affect the dataset through
in-place edits; ``df = df.dropna()`` vanished with the snippet, and the
statistical tool then read the raw table again. These tests pin the contract.
"""

from __future__ import annotations

import pandas as pd

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.base import ToolStatus
from tools.registry import ToolRegistry


def _state(df: pd.DataFrame) -> AnalysisState:
    state = AnalysisState(task="total sales", dataframe=df, dataset_info={"n_rows": len(df)})
    state.next_step()
    return state


def _dirty() -> pd.DataFrame:
    return pd.DataFrame(
        {"region": ["West", "West", "East", "West", None], "sales": [10.0, 10.0, "unknown", 30.0, 5.0]}
    )


def test_reassigning_df_makes_the_cleaned_frame_the_working_dataset_for_later_tools():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    cleaned = executor.execute(
        state,
        "python_analysis",
        {"code": "df = df[pd.to_numeric(df['sales'], errors='coerce').notna()]\nresult = len(df)"},
    )
    assert cleaned.status is ToolStatus.SUCCESS
    assert len(state.dataframe) == 4  # the 'unknown' row is gone
    assert state.dataset_info["n_rows"] == 5  # the input record is untouched
    change = state.working_frame_changes[0]
    assert (change["tool"], change["rows_before"], change["rows_after"]) == ("python_analysis", 5, 4)
    assert "Working dataset replaced: 5 -> 4 rows" in cleaned.summary

    # The statistical tool now reads the cleaned frame: the text value that made
    # it fail on the raw table is gone.
    stats_obs = executor.execute(state, "statistical_analysis", {"test": "describe_ci", "columns": ["sales"], "confidence": 0.95})
    assert stats_obs.status is ToolStatus.SUCCESS
    assert stats_obs.data["n"] == 4


def test_in_place_edit_that_changes_the_shape_is_recorded_as_a_change():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "df['sales_x2'] = 2\nresult = 1"})
    assert "sales_x2" in state.dataframe.columns
    change = state.working_frame_changes[0]
    assert change["columns_before"] == ["region", "sales"]
    assert change["columns_after"] == ["region", "sales", "sales_x2"]
    assert change["rows_before"] == change["rows_after"] == 5


def test_in_place_edit_that_keeps_the_shape_is_recorded_as_a_change():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    obs = executor.execute(state, "python_analysis", {"code": "df['region'] = df['region'].fillna('Unknown')\nresult = 1"})
    assert state.dataframe["region"].isna().sum() == 0
    change = state.working_frame_changes[0]
    assert change["in_place"] is True
    assert change["rows_before"] == change["rows_after"] == 5
    assert change["columns_before"] == change["columns_after"]
    assert "Working dataset changed (values or types, same shape)" in obs.summary
    assert "5 -> 5 rows (values or types changed)" in state.summary_for_llm()


def test_the_dataset_the_run_received_is_never_modified():
    raw = _dirty()
    state = _state(raw)
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "df['sales'] = pd.to_numeric(df['sales'], errors='coerce')\nresult = 1"})
    executor.execute(state, "python_analysis", {"code": "df.dropna(inplace=True)\nresult = len(df)"})
    assert len(state.dataframe) == 3
    assert [c["in_place"] for c in state.working_frame_changes] == [True, True]
    pd.testing.assert_frame_equal(state.initial_dataframe, _dirty())
    pd.testing.assert_frame_equal(raw, _dirty())


def test_the_frame_a_snippet_received_is_kept_as_it_was_before_the_snippet_ran():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "df['region'] = 'X'\nresult = 1"})
    assert list(state.last_input_dataframe["region"][:2]) == ["West", "West"]
    assert list(state.dataframe["region"][:2]) == ["X", "X"]


def test_replaying_the_logged_calls_from_the_initial_dataset_reproduces_every_output():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())
    calls = [
        "df['sales'] = pd.to_numeric(df['sales'], errors='coerce')\nresult = int(df['sales'].isna().sum())",
        "df = df.dropna()\nresult = len(df)",
        "result = df.groupby('region')['sales'].sum()",
    ]
    for code in calls:
        executor.execute(state, "python_analysis", {"code": code})
        state.next_step()

    replayed = AnalysisState(task="replay", dataframe=state.initial_dataframe.copy())
    replay_executor = ToolExecutor(ToolRegistry())
    for original in state.observations:
        replayed.next_step()
        again = replay_executor.execute(replayed, original.tool_name, original.tool_input)
        assert again.data == original.data
    pd.testing.assert_frame_equal(replayed.dataframe, state.dataframe)


def test_reassigning_df_without_changing_anything_is_not_a_change():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "df = df[df['sales'].notna()]\nresult = len(df)"})
    assert state.working_frame_changes == []


def test_snippet_that_only_computes_leaves_the_working_dataset_alone():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "result = len(df)"})
    assert state.working_frame_changes == []
    assert len(state.dataframe) == 5


def test_assigning_a_non_dataframe_to_df_does_not_replace_the_dataset():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())

    executor.execute(state, "python_analysis", {"code": "df = 5\nresult = 1"})
    assert isinstance(state.dataframe, pd.DataFrame)
    assert state.working_frame_changes == []


def test_duplicate_check_runs_on_the_frame_the_snippet_received_not_its_output():
    # The snippet computes on the input (duplicate West row included) and then
    # narrows the working dataset. Removing the duplicate changes the total, so
    # the check must fail even though the output has no duplicates.
    df = pd.DataFrame({"region": ["West", "East", "West"], "sales": [10.0, 5.0, 10.0]})
    state = _state(df)
    executor = ToolExecutor(ToolRegistry())

    obs = executor.execute(state, "python_analysis", {"code": "result = df['sales'].sum()\ndf = df.iloc[[0, 1]]"})
    assert obs.status is ToolStatus.SUCCESS
    assert len(state.dataframe) == 2  # the output is duplicate-free

    verification = Verifier().verify(state, obs)
    assert verification.passed is False
    assert verification.method == "duplicate_sensitivity"


def test_working_dataset_changes_appear_in_the_log_and_the_prompt():
    state = _state(_dirty())
    executor = ToolExecutor(ToolRegistry())
    executor.execute(state, "python_analysis", {"code": "df = df.dropna()\nresult = len(df)"})

    # dropna removes the row whose region is blank; the 'unknown' text row stays.
    log = state.to_log_dict()
    assert log["working_frame_changes"][0]["rows_after"] == 4
    prompt = state.summary_for_llm()
    assert "WORKING DATASET (what every tool reads): 4 rows x 2 columns" in prompt
    assert "step 1 python_analysis: 5 -> 4 rows" in prompt
