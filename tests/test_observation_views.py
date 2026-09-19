"""Each tool's compact, LLM-facing rendering of its result, and the data-quality
report of data_inspection that lets the agent discover cleaning problems."""

from __future__ import annotations

import pandas as pd
import pytest

from agent.executor import ToolExecutor
from agent.state import AnalysisState
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT

DIRTY_CSV = REPO_ROOT / "data" / "dirty_sales.csv"


@pytest.fixture(scope="module")
def dirty_df() -> pd.DataFrame:
    return pd.read_csv(DIRTY_CSV)


def _run(df: pd.DataFrame, tool: str, arguments: dict, tmp_path=None):
    state = AnalysisState(task="t", dataframe=df)
    state.next_step()
    registry = ToolRegistry()
    if tmp_path is not None:
        from tools.visualization import VisualizationTool

        registry.register(VisualizationTool(output_dir=str(tmp_path)))
    return ToolExecutor(registry).execute(state, tool, arguments)


# ---- data_inspection: data-quality report ---------------------------------------


def _issues(obs) -> dict[tuple[str, str | None], dict]:
    return {(i["kind"], i["column"]): i for i in obs.data["quality_issues"]}


def test_inspection_reports_every_injected_issue_type(dirty_df: pd.DataFrame):
    obs = _run(dirty_df, "data_inspection", {"aspect": "overview"})
    issues = _issues(obs)

    assert issues[("duplicates", None)]["count"] == 12
    assert issues[("missing_values", "region")]["count"] == 12
    assert issues[("non_numeric_text", "sales")]["count"] == 5
    assert "'unknown'" in issues[("non_numeric_text", "sales")]["detail"]
    assert issues[("outliers", "sales")]["count"] >= 6  # the six injected values
    assert issues[("negative_values", "quantity")]["count"] == 4
    assert ("outliers", "quantity") in issues


def test_inspection_finds_outliers_in_text_column_only_via_its_numeric_part(dirty_df: pd.DataFrame):
    """'sales' is stored as text, so describe() skips it; the quality report must not."""
    obs = _run(dirty_df, "data_inspection", {"aspect": "overview"})
    assert "sales" not in obs.data["describe"]
    assert ("outliers", "sales") in _issues(obs)


def test_inspection_quality_aspect_and_clean_data(sample_state: AnalysisState):
    obs = _run(sample_state.dataframe, "data_inspection", {"aspect": "quality"})
    kinds = {i["kind"] for i in obs.data["quality_issues"]}
    assert kinds == {"missing_values"}  # the tiny sample has blanks only, no duplicates or text-in-numbers


def test_inspection_view_lists_issues_within_budget(dirty_df: pd.DataFrame):
    obs = _run(dirty_df, "data_inspection", {"aspect": "overview"})
    assert "[duplicates]" in obs.view
    assert "[non_numeric_text] sales" in obs.view
    assert "exact duplicate rows: 12" in obs.view
    assert "missing: region=12" in obs.view
    assert len(obs.view) <= 800


# ---- python_analysis --------------------------------------------------------------


def test_python_view_scalar_is_exact(sample_state: AnalysisState):
    obs = _run(sample_state.dataframe, "python_analysis", {"code": "result = round(df['sales'].sum(), 2)"})
    assert obs.view == "scalar = 2054.2"


def test_python_view_large_numbers_are_not_rounded_to_scientific_notation():
    df = pd.DataFrame({"v": [1234567.891, 1.0]})
    obs = _run(df, "python_analysis", {"code": "result = float(df['v'].sum())"})
    assert obs.view == "scalar = 1234568.891"


def test_python_view_series_lists_entries(sample_state: AnalysisState):
    obs = _run(sample_state.dataframe, "python_analysis", {"code": "result = df.groupby('city')['sales'].sum()"})
    assert obs.view.startswith("series with 3 entries:")
    assert "Boston" in obs.view and "Chicago" in obs.view


def test_python_view_truncates_long_series_and_lists():
    df = pd.DataFrame({"g": range(100), "v": range(100)})
    series = _run(df, "python_analysis", {"code": "result = df.set_index('g')['v']"})
    assert "80 more entries" in series.view
    items = _run(df, "python_analysis", {"code": "result = list(range(100))"})
    assert "80 more items" in items.view


def test_python_view_dataframe_is_shape_columns_and_a_few_rows():
    df = pd.DataFrame({"a": range(500), "b": ["x"] * 500})
    obs = _run(df, "python_analysis", {"code": "result = df[df['a'] > 10]"})
    assert "dataframe 489 rows x 2 columns" in obs.view
    assert "484 more rows not shown" in obs.view
    assert len(obs.view) < 500


# ---- statistical_analysis -------------------------------------------------------------


def test_statistical_view_reports_all_scalars(sample_state: AnalysisState):
    obs = _run(sample_state.dataframe, "statistical_analysis", {"test": "pearsonr", "columns": ["sales", "satisfaction"]})
    assert "r=" in obs.view and "p_value=" in obs.view and "n=10" in obs.view

    ci = _run(sample_state.dataframe, "statistical_analysis", {"test": "describe_ci", "columns": ["satisfaction"]})
    assert "ci_low=" in ci.view and "ci_high=" in ci.view and "mean=" in ci.view


def test_statistical_view_reduces_contingency_table_to_its_shape(sample_state: AnalysisState):
    obs = _run(sample_state.dataframe, "statistical_analysis", {"test": "chi2_contingency", "columns": ["city", "department"]})
    assert "contingency" in obs.view
    assert "Electronics" not in obs.view  # the table itself is not sent


def test_statistical_error_on_text_column_is_visible_as_an_error(dirty_df: pd.DataFrame):
    obs = _run(
        dirty_df,
        "statistical_analysis",
        {"test": "ttest_ind", "columns": ["sales"], "group_by": "department", "groups": ["Electronics", "Clothing"]},
    )
    assert obs.status.value == "error"
    assert obs.view.startswith("ERROR:") and "could not convert string to float" in obs.view


# ---- visualization: the numbers a plot shows --------------------------------------------


def test_box_plot_view_exposes_outliers_the_llm_cannot_see_in_a_png(dirty_df: pd.DataFrame, tmp_path):
    obs = _run(dirty_df, "visualization", {"kind": "box", "x": "quantity"}, tmp_path)
    summary = obs.data["groups"]["quantity"]
    assert summary["n_outliers"] >= 4
    assert 455 in summary["outlier_extremes"]
    assert "median=" in obs.view and "outliers beyond whiskers" in obs.view
    assert obs.artifacts  # the image itself is an artifact, not part of the prompt


def test_histogram_bar_line_and_scatter_views(sample_state: AnalysisState, tmp_path):
    df = sample_state.dataframe
    hist = _run(df, "visualization", {"kind": "histogram", "x": "sales"}, tmp_path)
    assert "fullest bin" in hist.view and "counts=" in hist.view
    bar = _run(df, "visualization", {"kind": "bar", "x": "sales", "group_by": "city"}, tmp_path)
    assert "mean per group:" in bar.view and "Boston=" in bar.view
    line = _run(df, "visualization", {"kind": "line", "x": "sales", "y": "satisfaction"}, tmp_path)
    assert "y from" in line.view
    scatter = _run(df, "visualization", {"kind": "scatter", "x": "sales", "y": "satisfaction"}, tmp_path)
    assert "pearson r=" in scatter.view


def test_scatter_correlation_passes_the_verifier_range_check(sample_state: AnalysisState, tmp_path):
    from agent.verifier import Verifier

    obs = _run(sample_state.dataframe, "visualization", {"kind": "scatter", "x": "sales", "y": "satisfaction"}, tmp_path)
    assert "r" in obs.data
    assert Verifier().verify(AnalysisState(task="t", dataframe=sample_state.dataframe), obs).passed


@pytest.mark.parametrize("budget", [40, 120, 800])
def test_every_tool_view_respects_the_budget(dirty_df: pd.DataFrame, tmp_path, budget: int):
    registry = ToolRegistry()
    from tools.visualization import VisualizationTool

    registry.register(VisualizationTool(output_dir=str(tmp_path)))
    calls = [
        ("data_inspection", {"aspect": "overview"}),
        ("python_analysis", {"code": "result = df.head(50)"}),
        ("statistical_analysis", {"test": "pearsonr", "columns": ["quantity", "delivery_days"]}),
        ("visualization", {"kind": "box", "x": "quantity"}),
    ]
    for tool_name, arguments in calls:
        state = AnalysisState(task="t", dataframe=dirty_df)
        state.next_step()
        tool = registry.get(tool_name)
        result = tool.run(state, **arguments)
        assert result.ok, (tool_name, result.error)
        assert len(tool.describe_result(result.data, budget)) <= budget, tool_name


# ---- a column-scoped inspection must not report whole-row duplicates -------------------------
# (found in a real DeepSeek run: inspecting only 'sales' printed "exact duplicate rows: 28",
#  and the model then believed there were 28 duplicate rows instead of 12)


def test_column_scoped_duplicates_are_not_labelled_as_whole_row_duplicates(dirty_df: pd.DataFrame):
    obs = _run(dirty_df, "data_inspection", {"aspect": "overview", "columns": ["sales"]})

    assert obs.data["scoped_to"] == ["sales"]
    kinds = {i["kind"] for i in obs.data["quality_issues"]}
    assert "duplicates_in_columns" in kinds and "duplicates" not in kinds
    assert "exact duplicate rows" not in obs.view
    assert "NOT whole-row duplicates" in obs.view

    whole = _run(dirty_df, "data_inspection", {"aspect": "overview"})
    assert "exact duplicate rows: 12" in whole.view  # the unrestricted inspection is unchanged


def test_scoped_duplicates_become_a_correctly_labelled_finding(dirty_df: pd.DataFrame):
    from agent.state_update import update_after_observation

    state = AnalysisState(task="t", dataframe=dirty_df)
    for arguments in ({"aspect": "duplicates", "columns": ["sales"]}, {"aspect": "quality", "columns": ["sales"]}):
        state.next_step()
        obs = ToolExecutor(ToolRegistry()).execute(state, "data_inspection", arguments)
        update_after_observation(state, obs)

    assert {f.kind for f in state.findings if "duplicates" in f.kind} == {"duplicates_in_columns"}
    assert all("NOT whole-row" in f.description for f in state.findings if f.kind == "duplicates_in_columns")


# ---- the one-line summary (shown in the collapsed timeline) carries a result preview -----------


def test_python_summary_previews_the_result_instead_of_only_its_type(sample_state: AnalysisState):
    scalar = _run(sample_state.dataframe, "python_analysis", {"code": "result = round(df['sales'].sum(), 2)"})
    assert scalar.summary == "Executed code; scalar = 2054.2"

    grouped = _run(sample_state.dataframe, "python_analysis", {"code": "result = df.groupby('city')['sales'].sum()"})
    assert grouped.summary.startswith("Executed code; series with 3 entries:") and "Chicago" in grouped.summary

    big = _run(pd.DataFrame({"a": range(500)}), "python_analysis", {"code": "result = df"})
    assert len(big.summary) < 200  # a preview, however large the result


def test_visualization_summary_names_the_file_but_not_the_local_path(dirty_df: pd.DataFrame, tmp_path):
    obs = _run(dirty_df, "visualization", {"kind": "box", "x": "quantity"}, tmp_path)
    assert obs.summary.startswith("Saved box plot of 'quantity' as box_") and obs.summary.endswith(".png")
    assert str(tmp_path) not in obs.summary and "\\" not in obs.summary and "/" not in obs.summary
    assert obs.artifacts and str(tmp_path) in obs.artifacts[0]  # the artifact itself still carries the real path
