from __future__ import annotations

import os

from agent.state import AnalysisState
from tools.base import ToolStatus
from tools.data_inspection import DataInspectionTool
from tools.python_analysis import PythonAnalysisTool
from tools.statistical_analysis import StatisticalAnalysisTool
from tools.visualization import VisualizationTool


# ---- Data Inspection ----------------------------------------------------


def test_data_inspection_overview(sample_state: AnalysisState):
    result = DataInspectionTool().run(sample_state, aspect="overview")
    assert result.ok
    assert result.data["n_rows"] == len(sample_state.dataframe)
    assert "sales" in result.data["columns"]


def test_data_inspection_missing(sample_state: AnalysisState):
    result = DataInspectionTool().run(sample_state, aspect="missing")
    assert result.ok
    assert result.data["missing_counts"]["sales"] == 1
    assert result.data["missing_counts"]["satisfaction"] == 1


def test_data_inspection_unknown_aspect(sample_state: AnalysisState):
    result = DataInspectionTool().run(sample_state, aspect="not_a_thing")
    assert not result.ok
    assert result.status is ToolStatus.ERROR


def test_data_inspection_unknown_column(sample_state: AnalysisState):
    result = DataInspectionTool().run(sample_state, aspect="schema", columns=["nope"])
    assert not result.ok


# ---- Python Analysis ------------------------------------------------------


def test_python_analysis_groupby_mean(sample_state: AnalysisState):
    tool = PythonAnalysisTool()
    result = tool.run(sample_state, code="result = df.groupby('city')['sales'].mean()")
    assert result.ok
    assert result.data["kind"] == "series"
    assert "New York" in result.data["value"]


def test_python_analysis_missing_result_variable(sample_state: AnalysisState):
    result = PythonAnalysisTool().run(sample_state, code="x = 1 + 1")
    assert not result.ok
    assert "result" in result.error


def test_python_analysis_syntax_error_is_captured(sample_state: AnalysisState):
    result = PythonAnalysisTool().run(sample_state, code="result = (")
    assert not result.ok
    assert result.status is ToolStatus.ERROR


def test_python_analysis_blocks_builtin_access(sample_state: AnalysisState):
    result = PythonAnalysisTool().run(sample_state, code="result = __import__('os').getcwd()")
    assert not result.ok


def test_python_analysis_allows_print_locals_and_re(sample_state: AnalysisState):
    code = "import re\nprint('rows', len(df))\nresult = 'df' in locals() and bool(re.match(r'\\d+', '42'))"
    result = PythonAnalysisTool().run(sample_state, code=code)
    assert result.ok, result.error
    assert result.data["value"] is True
    assert result.data["stdout"] == f"rows {len(sample_state.dataframe)}"


# ---- Statistical Analysis --------------------------------------------------


def test_statistical_pearsonr(sample_state: AnalysisState):
    result = StatisticalAnalysisTool().run(sample_state, test="pearsonr", columns=["sales", "satisfaction"])
    assert result.ok
    assert -1.0 <= result.data["r"] <= 1.0
    assert 0.0 <= result.data["p_value"] <= 1.0


def test_statistical_ttest(sample_state: AnalysisState):
    result = StatisticalAnalysisTool().run(sample_state, test="ttest_ind", columns=["sales", "satisfaction"])
    assert result.ok
    assert "p_value" in result.data


def test_statistical_describe_ci(sample_state: AnalysisState):
    result = StatisticalAnalysisTool().run(sample_state, test="describe_ci", columns=["sales"])
    assert result.ok
    assert result.data["ci_low"] <= result.data["mean"] <= result.data["ci_high"]


def test_statistical_chi2(sample_state: AnalysisState):
    result = StatisticalAnalysisTool().run(sample_state, test="chi2_contingency", columns=["city", "department"])
    assert result.ok
    assert 0.0 <= result.data["p_value"] <= 1.0


def test_statistical_wrong_column_count(sample_state: AnalysisState):
    result = StatisticalAnalysisTool().run(sample_state, test="pearsonr", columns=["sales"])
    assert not result.ok


# ---- Visualization ----------------------------------------------------------


def test_visualization_histogram_creates_file(sample_state: AnalysisState, tmp_path):
    tool = VisualizationTool(output_dir=str(tmp_path))
    result = tool.run(sample_state, kind="histogram", x="sales")
    assert result.ok
    assert len(result.artifacts) == 1
    assert os.path.exists(result.artifacts[0])


def test_visualization_bar_requires_group_by(sample_state: AnalysisState, tmp_path):
    tool = VisualizationTool(output_dir=str(tmp_path))
    result = tool.run(sample_state, kind="bar", x="sales")
    assert not result.ok


def test_visualization_scatter(sample_state: AnalysisState, tmp_path):
    tool = VisualizationTool(output_dir=str(tmp_path))
    result = tool.run(sample_state, kind="scatter", x="sales", y="satisfaction")
    assert result.ok
    assert os.path.exists(result.artifacts[0])


# ---- Fixes from the 2026-11-12 trial run -------------------------------------


def test_python_analysis_allows_numpy_internal_imports(sample_state: AnalysisState):
    result = PythonAnalysisTool().run(sample_state, code="import numpy.linalg\nresult = str(df['sales'].dtype)")
    assert result.ok, result.error


def test_statistical_ttest_groups_given_as_text_match_integer_labels():
    import pandas as pd

    frame = pd.DataFrame({"cnt": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0], "workingday": [0, 0, 0, 1, 1, 1]})
    state = AnalysisState(task="t", dataframe=frame)
    result = StatisticalAnalysisTool().run(state, test="ttest_ind", columns=["cnt"], group_by="workingday", groups=["1", "0"])
    assert result.ok, result.error


def test_visualization_bar_and_box_read_x_as_groups_when_y_is_given(sample_state: AnalysisState, tmp_path):
    tool = VisualizationTool(output_dir=str(tmp_path))
    bar = tool.run(sample_state, kind="bar", x="city", y="sales")
    assert bar.ok, bar.error
    assert (bar.data["value_column"], bar.data["group_column"]) == ("sales", "city")
    box = tool.run(sample_state, kind="box", x="city", y="sales", group_by="city")
    assert box.ok, box.error
    assert (box.data["value_column"], box.data["group_column"]) == ("sales", "city")
    old_way = tool.run(sample_state, kind="bar", x="sales", group_by="city")
    assert old_way.data["values"] == bar.data["values"]
