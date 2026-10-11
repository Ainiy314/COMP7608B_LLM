"""Cross-tool check: a result is compared with an independent computation of the same quantity.

The check is executable: a tool call that carries ``check_of`` (the step number of an
earlier scalar result) is compared with that result. No LLM is involved.
"""

from __future__ import annotations

import pandas as pd

from agent.executor import ToolExecutor
from agent.revision import Reviser
from agent.state import AnalysisState, VerificationResult
from agent.verifier import CrossCheckStrategy, Verifier
from tools.registry import ToolRegistry


def _run(df: pd.DataFrame, steps: list[tuple[str, dict]]):
    """Execute each (tool, arguments) in order on one state; return the state and the last verification."""
    state = AnalysisState(task="t", dataframe=df, dataset_info={"n_rows": len(df)})
    executor = ToolExecutor(ToolRegistry())
    verifier = Verifier()
    verification = None
    for tool, arguments in steps:
        state.next_step()
        observation = executor.execute(state, tool, arguments)
        verification = verifier.verify(state, observation)
    return state, verification


def _sales() -> pd.DataFrame:
    return pd.DataFrame({"region": ["West", "West", "East"], "sales": [10.0, 20.0, 5.0]})


def test_two_methods_that_agree_pass_the_check():
    state, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = df.loc[df['region'] == 'West', 'sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data WHERE region = 'West'", "check_of": 1}),
        ],
    )
    # The verifier merges passing checks into one result; the cross-check's own result carries the evidence.
    assert verification.passed is True
    assert "cross_check" in verification.method
    result = CrossCheckStrategy().check(state, state.observations[-1])
    assert result.passed is True
    assert result.evidence["reference_value"] == result.evidence["checked_value"] == 30.0


def test_two_methods_that_disagree_fail_and_say_both_values():
    # The python result is correct; the SQL query forgets the filter, so it disagrees.
    _, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = df.loc[df['region'] == 'West', 'sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 1}),
        ],
    )
    assert verification.passed is False
    assert verification.method == "cross_check"
    assert "step 1 (python_analysis) gives 30.0" in verification.reason
    assert "sql_analysis gives 35.0" in verification.reason


def test_a_check_against_a_step_that_does_not_exist_fails():
    _, verification = _run(_sales(), [("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 7})])
    assert verification.passed is False
    assert verification.method == "cross_check"
    assert "no earlier successful result at step 7" in verification.reason


def test_a_check_against_the_same_or_a_later_step_fails():
    # A query cannot check a result that has not been produced yet (its own step, or a later one).
    state = AnalysisState(task="t", dataframe=_sales(), dataset_info={})
    state.next_step()
    observation = ToolExecutor(ToolRegistry()).execute(state, "sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 1})
    result = CrossCheckStrategy().check(state, observation)
    assert result.passed is False
    assert "no earlier successful result at step 1" in result.reason


def test_a_number_that_is_nowhere_in_the_table_it_checks_is_a_disagreement():
    # Per-region totals are 30 and 5; the overall total 35 is neither of them.
    _, verification = _run(
        _sales(),
        [
            ("sql_analysis", {"query": "SELECT region, SUM(sales) FROM data GROUP BY region"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 1}),
        ],
    )
    assert verification.passed is False
    assert "[35.0] has no equal value in the other result" in verification.reason


def test_a_number_that_equals_one_entry_of_the_result_it_checks_agrees():
    _, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = df.groupby('region')['sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data WHERE region = 'West'", "check_of": 1}),
        ],
    )
    assert verification.passed is True


def test_group_results_are_compared_by_group_label():
    # The SQL result has one labelled row; the python result names every group.
    state, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = df.groupby('region')['sales'].mean()"}),
            ("sql_analysis", {"query": "SELECT region, AVG(sales) AS m FROM data GROUP BY region ORDER BY m DESC LIMIT 1", "check_of": 1}),
        ],
    )
    assert verification.passed is True
    compared = CrossCheckStrategy().check(state, state.observations[-1]).evidence["compared"]
    assert compared == [{"name": "west", "reference": 15.0, "checked": 15.0}]


def test_a_group_whose_value_differs_is_a_disagreement_even_if_the_number_occurs_elsewhere():
    # SQL labels the East total 30, which is the West total in the python result.
    _, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = df.groupby('region')['sales'].sum()"}),
            ("sql_analysis", {"query": "SELECT 'East' AS region, 30.0 AS total", "check_of": 1}),
        ],
    )
    assert verification.passed is False
    assert "gives 5.0, sql_analysis gives 30.0 for 'east'" in verification.reason


def test_a_dict_and_a_one_row_table_are_compared_by_column_name():
    _, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = {'west_total': 30.0, 'east_total': 5.0, 'share': 30.0 / 35.0 * 100}"}),
            (
                "sql_analysis",
                {
                    "query": (
                        "SELECT SUM(CASE WHEN region = 'West' THEN sales END) AS west_total, "
                        "SUM(CASE WHEN region = 'East' THEN sales END) AS east_total, "
                        "ROUND(100.0 * SUM(CASE WHEN region = 'West' THEN sales END) / SUM(sales), 8) AS share FROM data"
                    ),
                    "check_of": 1,
                },
            ),
        ],
    )
    assert verification.passed is True


def test_results_without_numbers_cannot_be_checked():
    _, verification = _run(
        _sales(),
        [
            ("python_analysis", {"code": "result = 'West'"}),
            ("sql_analysis", {"query": "SELECT SUM(sales) FROM data", "check_of": 1}),
        ],
    )
    assert verification.passed is False
    assert "needs numbers on both sides" in verification.reason


def test_an_observation_without_check_of_is_not_cross_checked():
    state, verification = _run(_sales(), [("python_analysis", {"code": "result = df['sales'].sum()"})])
    assert verification.method != "cross_check"
    assert CrossCheckStrategy().applies_to(state.observations[0]) is False


def test_a_failed_cross_check_leads_to_revision_with_its_own_label():
    failed = VerificationResult(passed=False, reason="disagreement", method="cross_check")
    decision = Reviser().decide(AnalysisState(task="t", dataframe=_sales(), dataset_info={}), None, failed)
    assert decision.should_retry is True
    assert decision.strategy == "resolve_cross_tool_disagreement"


def test_the_cross_check_catches_the_known_sql_pitfall_on_dirty_text():
    # CAST('unknown' AS REAL) is 0 in SQLite, so an unguarded SUM can disagree with
    # a pandas computation that drops non-numeric rows. The check makes that visible.
    df = pd.DataFrame({"region": ["West", "West", "West"], "sales": [10.0, 20000.0, "unknown"]})
    _, verification = _run(
        df,
        [
            ("python_analysis", {"code": "s = pd.to_numeric(df['sales'], errors='coerce')\nresult = s[s <= 10000].sum()"}),
            ("sql_analysis", {"query": "SELECT SUM(CAST(sales AS REAL)) FROM data WHERE region = 'West'", "check_of": 1}),
        ],
    )
    assert verification.passed is False
    assert "gives 10.0" in verification.reason
