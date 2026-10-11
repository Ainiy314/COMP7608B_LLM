from __future__ import annotations

from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.statistical_analysis import StatisticalAnalysisTool


def test_an_undefined_pearson_r_is_reported_as_undefined_not_as_a_mismatch():
    """A constant column makes r NaN in the tool and in the recomputation. The
    two agree; the step still must not pass, and the reason must say why."""
    import pandas as pd

    from agent.verifier import RecomputationStrategy

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [5.0, 5.0, 5.0, 5.0]})
    state = AnalysisState(task="t", dataframe=df, initial_dataframe=df.copy(), dataset_info={})
    arguments = {"test": "pearsonr", "columns": ["x", "y"]}
    result = StatisticalAnalysisTool().run(state, **arguments)
    state.next_step()
    obs = state.record_observation("statistical_analysis", arguments, result)

    recomputation = RecomputationStrategy().check(state, obs)
    assert recomputation.outcome == "failure" and not recomputation.passed
    assert "undefined" in recomputation.reason and "mismatch" not in recomputation.reason
    assert recomputation.evidence["undefined"] is True

    combined = Verifier().verify(state, obs)
    assert combined.outcome == "failure" and "mismatch" not in combined.reason

    # A reported value against an undefined recomputation is still a real disagreement.
    obs.data["r"] = 0.5
    disagreement = RecomputationStrategy().check(state, obs)
    assert disagreement.outcome == "failure" and "mismatch" in disagreement.reason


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
