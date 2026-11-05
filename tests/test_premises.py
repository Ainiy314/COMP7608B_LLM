"""Stage 3a (RELIABILITY.md 7.2): ``statistical_analysis`` records the premises
of each test in ``premises``. The block is a diagnosis of the computation, not
a result: it changes no check outcome, and its numbers are not sources for an
answer."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from agent.executor import ToolExecutor
from agent.numbers import evidence_values
from agent.provenance import output_values, step_output
from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.registry import ToolRegistry
from tools.statistical_analysis import PREMISES_SCHEMA_VERSION, StatisticalAnalysisTool


def _state(df: pd.DataFrame) -> AnalysisState:
    return AnalysisState(task="t", dataframe=df, initial_dataframe=df.copy(), dataset_info={})


def _step(state: AnalysisState, tool: str, **arguments):
    """Run one tool call and its step check, recording both as the agent does."""
    state.next_step()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy warns about the degenerate inputs these tests use on purpose
        observation = ToolExecutor(ToolRegistry()).execute(state, tool, arguments)
        check = Verifier().verify(state, observation)
    state.record_verification(
        passed=check.passed,
        reason=check.reason,
        method=check.method,
        evidence=check.evidence,
        confidence=check.confidence,
        outcome=check.outcome,
        issues=check.issues,
    )
    return observation, check


def _diagnostic(observation, name: str) -> dict:
    [found] = [d for d in observation.data["premises"]["diagnostics"] if d["name"] == name]
    return found


def _correlated(n: int, n_missing: int = 0) -> pd.DataFrame:
    x = np.arange(n, dtype=float)
    y = 2 * x + np.tile([0.0, 1.5, -1.0, 0.5], n)[:n]
    y[:n_missing] = np.nan
    return pd.DataFrame({"x": x, "y": y})


# ---- the three kinds of diagnosis ------------------------------------------------------------


def test_every_successful_test_carries_a_premises_block_and_keeps_its_old_fields():
    df = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 6], "w": [2.0, 1, 4, 3, 6, 5], "g": list("aabbab"), "h": list("uvuvvu")})
    expected_fields = {
        "ttest_ind": {"statistic", "p_value", "mean_a", "mean_b", "n_a", "n_b"},
        "pearsonr": {"r", "p_value", "n"},
        "chi2_contingency": {"chi2", "p_value", "dof", "table"},
        "describe_ci": {"mean", "std", "n", "confidence", "ci_low", "ci_high"},
    }
    calls = {
        "ttest_ind": {"columns": ["v"], "group_by": "g"},
        "pearsonr": {"columns": ["v", "w"]},
        "chi2_contingency": {"columns": ["g", "h"]},
        "describe_ci": {"columns": ["v"]},
    }
    for test, arguments in calls.items():
        observation, _ = _step(_state(df), "statistical_analysis", test=test, **arguments)
        premises = observation.data["premises"]
        assert set(observation.data) == expected_fields[test] | {"premises"}, test
        assert premises["schema_version"] == PREMISES_SCHEMA_VERSION and premises["test"] == test
        assert set(premises) == {"schema_version", "test", "rows", "diagnostics"}
        json.dumps(observation.data)  # plain JSON types only


def test_pearson_with_two_pairs_is_recorded_as_uninformative_but_still_returned_and_still_passes():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [5.0, 7.0, None, None]})
    observation, check = _step(_state(df), "statistical_analysis", test="pearsonr", columns=["x", "y"])

    assert observation.status.value == "success"
    assert observation.data["r"] == pytest.approx(1.0)  # computable, and necessarily +1 or -1
    diagnostic = _diagnostic(observation, "pearson_sample_size")
    assert diagnostic["met"] is False and diagnostic["observed"] == {"n_used": 2}
    assert check.outcome == "pass"  # the diagnosis is not a verdict
    assert "Premise not met (pearson_sample_size)" in StatisticalAnalysisTool().describe_result(observation.data, 800)


def test_pearson_with_three_pairs_meets_the_sample_size_premise():
    observation, check = _step(_state(_correlated(3)), "statistical_analysis", test="pearsonr", columns=["x", "y"])
    assert _diagnostic(observation, "pearson_sample_size")["met"] is True
    assert check.outcome == "pass"
    assert "Premise not met" not in StatisticalAnalysisTool().describe_result(observation.data, 800)


def _hand_expected(df: pd.DataFrame, a: str, b: str) -> np.ndarray:
    table = pd.crosstab(df[a], df[b]).to_numpy(dtype=float)
    return np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()


def test_chi_square_records_the_expected_frequencies_against_cochrans_rule():
    sparse = pd.DataFrame({"a": list("ppqqq"), "b": list("uvuuv")})  # 2x2, 5 observations
    dense = pd.DataFrame({"a": ["p"] * 60 + ["q"] * 60, "b": (["u"] * 20 + ["v"] * 20 + ["w"] * 20) * 2})  # 2x3

    observation, sparse_check = _step(_state(sparse), "statistical_analysis", test="chi2_contingency", columns=["a", "b"])
    diagnostic = _diagnostic(observation, "chi2_expected_frequencies")
    expected = _hand_expected(sparse, "a", "b")
    assert diagnostic["observed"]["min_expected"] == pytest.approx(expected.min()) == pytest.approx(0.8)
    assert diagnostic["observed"]["n_cells_below_5"] == int((expected < 5).sum()) == 4
    assert diagnostic["observed"]["n_cells_below_1"] == int((expected < 1).sum()) == 1
    assert diagnostic["observed"]["share_cells_below_5"] == pytest.approx(1.0)
    assert (diagnostic["observed"]["n_rows"], diagnostic["observed"]["n_columns"]) == (2, 2)
    assert diagnostic["observed"]["continuity_correction"] is True  # scipy corrects a 2x2 table
    assert diagnostic["met"] is False and "Cochran" in diagnostic["rule"]

    observation, dense_check = _step(_state(dense), "statistical_analysis", test="chi2_contingency", columns=["a", "b"])
    diagnostic = _diagnostic(observation, "chi2_expected_frequencies")
    assert diagnostic["observed"]["min_expected"] == pytest.approx(_hand_expected(dense, "a", "b").min()) == pytest.approx(20.0)
    assert diagnostic["observed"]["n_cells_below_5"] == 0 and diagnostic["observed"]["continuity_correction"] is False
    assert (diagnostic["observed"]["n_rows"], diagnostic["observed"]["n_columns"]) == (2, 3)
    assert diagnostic["met"] is True

    # Whether the premise holds changes nothing about the step's check.
    assert sparse_check.outcome == dense_check.outcome == "pass"
    assert sparse_check.method == dense_check.method


def test_cochrans_rule_tolerates_a_fifth_of_the_cells_below_five_but_none_below_one():
    from tools.statistical_analysis import _expected_frequencies

    ten_cells = np.array([[4.0, 4.0, 6, 6, 6], [6.0, 6, 6, 6, 6]])  # 2 of 10 below 5
    assert _expected_frequencies(ten_cells, dof=4)["met"] is True
    ten_cells[0, 2] = 4.0  # 3 of 10
    assert _expected_frequencies(ten_cells, dof=4)["met"] is False
    assert _expected_frequencies(np.array([[0.9, 8.0, 8, 8, 8], [8.0, 8, 8, 8, 8]]), dof=4)["met"] is False


def _assert_rows_add_up(rows: dict) -> None:
    assert rows["n_input"] == rows["n_used"] + rows["n_excluded"]
    assert sum(entry["n"] for entry in rows["excluded"]) == rows["n_excluded"]
    assert all(entry["n"] > 0 for entry in rows["excluded"])


def test_excluded_rows_are_counted_by_reason_and_add_up():
    # A missing value in a column the test uses.
    observation, _ = _step(_state(_correlated(12, n_missing=4)), "statistical_analysis", test="pearsonr", columns=["x", "y"])
    rows = observation.data["premises"]["rows"]
    _assert_rows_add_up(rows)
    assert (rows["n_input"], rows["n_used"], rows["n_excluded"]) == (12, 8, 4)
    assert rows["excluded"] == [
        {"reason": "missing_value", "columns": ["x", "y"], "how": "any", "n": 4, "missing_by_column": {"x": 0, "y": 4}}
    ]

    # A t-test restricted to two of three groups also leaves the third group out.
    df = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 6, 7, None], "g": list("aabbccba")})
    observation, _ = _step(_state(df), "statistical_analysis", test="ttest_ind", columns=["v"], group_by="g", groups=["a", "b"])
    rows = observation.data["premises"]["rows"]
    _assert_rows_add_up(rows)
    assert (rows["n_input"], rows["n_used"]) == (8, 5)
    assert {entry["reason"]: entry["n"] for entry in rows["excluded"]} == {"missing_value": 1, "other_group": 2}

    # Chi-square: a row with either column empty is not in the table.
    df = pd.DataFrame({"a": list("ppqqq") + [None, "p"], "b": list("uvuuv") + ["u", None]})
    observation, _ = _step(_state(df), "statistical_analysis", test="chi2_contingency", columns=["a", "b"])
    rows = observation.data["premises"]["rows"]
    _assert_rows_add_up(rows)
    assert (rows["n_input"], rows["n_used"], rows["n_excluded"]) == (7, 5, 2)

    # Mean with a confidence interval.
    observation, _ = _step(_state(pd.DataFrame({"p": [1.0, 2, 3, None]})), "statistical_analysis", test="describe_ci", columns=["p"])
    rows = observation.data["premises"]["rows"]
    _assert_rows_add_up(rows)
    assert (rows["n_used"], rows["n_excluded"]) == (3, 1)

    # Two columns compared directly: each drops its own missing values.
    df = pd.DataFrame({"p": [1.0, 2, 3, None], "q": [2.0, None, 4, None]})
    observation, _ = _step(_state(df), "statistical_analysis", test="ttest_ind", columns=["p", "q"])
    rows = observation.data["premises"]["rows"]
    _assert_rows_add_up(rows)
    assert rows["values_used"] == {"p": 3, "q": 2} and rows["n_excluded"] == 1
    assert rows["excluded"][0]["how"] == "all"


def test_nothing_excluded_gives_an_empty_list_and_no_note_for_the_model():
    observation, _ = _step(_state(_correlated(12)), "statistical_analysis", test="pearsonr", columns=["x", "y"])
    rows = observation.data["premises"]["rows"]
    assert rows == {"n_input": 12, "n_used": 12, "n_excluded": 0, "excluded": []}
    assert "Rows used" not in StatisticalAnalysisTool().describe_result(observation.data, 800)


# ---- what must not change --------------------------------------------------------------------


def test_the_failures_that_existed_before_are_the_same_failures():
    # One group of a t-test has a single value: the statistic is NaN.
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 9.0], "g": ["a", "a", "a", "b"]})
    observation, check = _step(_state(df), "statistical_analysis", test="ttest_ind", columns=["v"], group_by="g")
    assert check.outcome == "failure" and check.method == "numeric_constraint"
    assert check.reason == "statistic is not finite (nan); p_value is not finite (nan)"

    # A constant column: r is undefined.
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [5.0, 5.0, 5.0, 5.0]})
    observation, check = _step(_state(df), "statistical_analysis", test="pearsonr", columns=["x", "y"])
    assert check.outcome == "failure" and check.method == "numeric_constraint"
    assert check.evidence["failed_checks"] == ["numeric_constraint", "recomputation"]

    # Too few values for a confidence interval: the tool refuses, and reports no premises.
    observation, check = _step(_state(pd.DataFrame({"x": [1.0, None, None]})), "statistical_analysis", test="describe_ci", columns=["x"])
    assert observation.status.value == "error" and "premises" not in observation.data
    assert check.outcome == "failure" and check.method == "execution_status"

    # More than two groups without `groups`: the tool refuses.
    df = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 6], "g": list("aabbcc")})
    observation, check = _step(_state(df), "statistical_analysis", test="ttest_ind", columns=["v"], group_by="g")
    assert observation.status.value == "error" and check.method == "execution_status"


def test_a_diagnostic_number_is_not_a_source_for_an_answer():
    state = _state(_correlated(40, n_missing=14))
    observation, _ = _step(state, "statistical_analysis", test="pearsonr", columns=["x", "y"])
    assert observation.data["premises"]["rows"]["n_excluded"] == 14

    # 14 is in the raw result, but only inside the diagnosis.
    assert 14.0 in evidence_values([json.dumps(observation.data)])
    assert 14.0 not in output_values(observation)
    assert "premises" not in step_output(observation)

    r = observation.data["r"]
    grounded = Verifier().verify_final(state, f"The correlation is r = {r:.4f} over 26 pairs.", [1])
    assert grounded.outcome == "pass"

    cites_diagnosis = Verifier().verify_final(state, f"The correlation is r = {r:.4f}; 14 rows were left out.", [1])
    assert cites_diagnosis.outcome == "failure"
    assert "answer states numbers that no step returned: ['14']" in cites_diagnosis.reason


def test_a_cross_check_never_pairs_a_number_with_a_diagnostic_number():
    state = _state(_correlated(40, n_missing=14))
    _step(state, "statistical_analysis", test="pearsonr", columns=["x", "y"])
    _, check = _step(state, "sql_analysis", query="SELECT COUNT(*) - COUNT(y) FROM data", check_of=1)  # 14 as well

    cross = next(issue for issue in check.issues if issue["method"] == "cross_check")
    assert check.outcome == "unable_to_check" and cross["outcome"] == "unable_to_check"


def test_a_premise_that_is_not_met_changes_neither_the_step_nor_the_answer():
    """The same sparse chi-square step, once as the tool returns it and once
    with the diagnosis removed: every conclusion is identical."""
    df = pd.DataFrame({"a": list("ppqqqpq"), "b": list("uvuuvvu")})
    conclusions = []
    for keep_premises in (True, False):
        state = _state(df)
        observation, check = _step(state, "statistical_analysis", test="chi2_contingency", columns=["a", "b"])
        assert _diagnostic(observation, "chi2_expected_frequencies")["met"] is False
        if not keep_premises:
            del observation.data["premises"]
        answer = f"Chi-square = {observation.data['chi2']:.4f}, p = {observation.data['p_value']:.4f}."
        final = Verifier().verify_final(state, answer, [1])
        conclusions.append((check.outcome, check.method, check.blocks_answer, final.outcome, final.evidence["provenance"]["status"]))
        assert state.revisions == [] and state.revision_count == 0

    assert conclusions[0] == conclusions[1]
    assert conclusions[0][0] == "pass" and conclusions[0][2] is False


def test_a_result_recorded_before_premises_existed_still_reads():
    old = {"r": 0.5, "p_value": 0.01, "n": 30}
    assert StatisticalAnalysisTool().describe_result(old, 800) == "r=0.5, p_value=0.01, n=30"

    state = _state(_correlated(12))
    observation, _ = _step(state, "statistical_analysis", test="pearsonr", columns=["x", "y"])
    del observation.data["premises"]
    assert step_output(observation) == observation.data
    assert Verifier().verify(state, observation).outcome == "pass"
