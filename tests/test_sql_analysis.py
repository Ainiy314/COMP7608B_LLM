"""sql_analysis: one read-only SELECT over the working dataset."""

from __future__ import annotations

import pandas as pd

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from tools.base import ToolStatus
from tools.registry import ToolRegistry
from tools.sql_analysis import SQLAnalysisTool, read_only_error


def _state(df: pd.DataFrame) -> AnalysisState:
    state = AnalysisState(task="t", dataframe=df, dataset_info={"n_rows": len(df)})
    state.next_step()
    return state


def _sales() -> pd.DataFrame:
    return pd.DataFrame({"region": ["West", "West", "East"], "sales": [10.0, 20.0, 5.0]})


def test_a_single_value_comes_back_as_a_scalar():
    result = SQLAnalysisTool().run(_state(_sales()), query="SELECT SUM(sales) FROM data WHERE region = 'West'")
    assert result.status is ToolStatus.SUCCESS
    assert result.data["kind"] == "scalar"
    assert result.data["value"] == 30.0


def test_several_rows_come_back_with_column_names():
    result = SQLAnalysisTool().run(
        _state(_sales()), query="SELECT region, SUM(sales) AS total FROM data GROUP BY region ORDER BY region"
    )
    assert result.data["kind"] == "rows"
    assert result.data["columns"] == ["region", "total"]
    assert result.data["value"] == [["East", 5.0], ["West", 30.0]]


def test_the_query_reads_the_working_dataset_not_the_input():
    # A cleaning step (python) replaces the working dataset; SQL must see the cleaned rows.
    state = _state(pd.DataFrame({"region": ["West", "West", None], "sales": [10.0, 20.0, 5.0]}))
    executor = ToolExecutor(ToolRegistry())
    executor.execute(state, "python_analysis", {"code": "df = df.dropna()\nresult = len(df)"})

    obs = executor.execute(state, "sql_analysis", {"query": "SELECT COUNT(*) FROM data"})
    assert obs.data["value"] == 2


def test_only_one_read_only_select_is_allowed():
    tool = SQLAnalysisTool()
    state = _state(_sales())
    for bad in [
        "DELETE FROM data",
        "DROP TABLE data",
        "SELECT 1; DELETE FROM data",
        "PRAGMA table_info(data)",
        "   ",
    ]:
        result = tool.run(state, query=bad)
        assert result.status is ToolStatus.ERROR, bad
    assert len(state.dataframe) == 3  # nothing was touched
    assert read_only_error("with x as (select 1) select * from x") is None


def test_a_syntax_error_is_reported_not_raised():
    result = SQLAnalysisTool().run(_state(_sales()), query="SELECT FROM WHERE")
    assert result.status is ToolStatus.ERROR
    assert "SQL error" in result.error


def test_long_results_are_cut_and_marked():
    tool = SQLAnalysisTool()
    tool.MAX_ROWS = 2
    result = tool.run(_state(_sales()), query="SELECT region, sales FROM data")
    assert len(result.data["value"]) == 2
    assert result.data["truncated"] is True
    assert "truncated" in tool.describe_result(result.data, 500)


def test_check_of_is_recorded_in_the_result_for_the_verifier():
    result = SQLAnalysisTool().run(_state(_sales()), query="SELECT SUM(sales) FROM data", check_of=2)
    assert result.data["check_of"] == 2
