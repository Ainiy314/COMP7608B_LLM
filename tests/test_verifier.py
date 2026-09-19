from __future__ import annotations

from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.statistical_analysis import StatisticalAnalysisTool


def test_verifier_passes_valid_pearsonr(sample_state: AnalysisState):
    tool = StatisticalAnalysisTool()
    result = tool.run(sample_state, test="pearsonr", columns=["sales", "satisfaction"])
    sample_state.next_step()
    obs = sample_state.record_observation("statistical_analysis", {"test": "pearsonr", "columns": ["sales", "satisfaction"]}, result)

    verification = Verifier().verify(sample_state, obs)
    assert verification.passed
    assert verification.status == "PASS"
    assert "recomputation" in verification.method
    assert verification.confidence is not None
    assert verification.confidence > 0.99


def test_verifier_catches_execution_error(sample_state: AnalysisState):
    tool = StatisticalAnalysisTool()
    result = tool.run(sample_state, test="pearsonr", columns=["sales"])  # wrong arity -> error
    sample_state.next_step()
    obs = sample_state.record_observation("statistical_analysis", {"test": "pearsonr", "columns": ["sales"]}, result)

    verification = Verifier().verify(sample_state, obs)
    assert not verification.passed
    assert verification.status == "FAIL"
    assert verification.method == "execution_status"


def test_verifier_catches_out_of_range_constraint(sample_state: AnalysisState):
    from tools.base import ToolResult, ToolStatus

    sample_state.next_step()
    bad_result = ToolResult(
        tool_name="statistical_analysis",
        status=ToolStatus.SUCCESS,
        summary="fabricated bad result",
        data={"r": 1.5, "p_value": 0.5},
    )
    obs = sample_state.record_observation("statistical_analysis", {"test": "pearsonr", "columns": ["sales", "satisfaction"]}, bad_result)

    verification = Verifier().verify(sample_state, obs)
    assert not verification.passed
    assert verification.method == "numeric_constraint"
