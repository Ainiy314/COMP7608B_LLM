"""Build ``data/tasks.json``: the evaluation tasks for ``data/dirty_sales.csv``.

Every ground-truth value is *computed here* from the CSV with plain
pandas/scipy -- deliberately independent of the agent's tools, so the answer
key never shares a bug with the system under test. Re-running this script
reproduces the file exactly (``tests/test_tasks_file.py`` checks that).

    python scripts/build_tasks.py           # rewrite data/tasks.json
    python scripts/build_tasks.py --check   # exit 1 if the file is out of date

Task design
-----------
* Each task states the data-quality rule it expects in the question, so the
  ground truth is unambiguous. "RULES_A" below is the standard rule set.
* Most tasks are *traps*: the answer computed naively on the data as given
  differs from the correct answer, because of the injected issues (exact
  duplicates, text in the numeric ``sales`` column, sales outliers, invalid
  quantities/ratings). ``metadata.naive_answer`` records that wrong answer so
  results can show *which* mistake a system made.
* ``valid_tools`` lists every tool that is a reasonable choice at some point
  in solving the task (several are valid); it is used by the coarse
  tool-selection metric (DECISIONS.md D6-D8).

Task ids/categories/tolerances are a draft for the team to review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "data" / "dirty_sales.csv"
TASKS_PATH = REPO_ROOT / "data" / "tasks.json"
DATASET = "data/dirty_sales.csv"

RULES_A = (
    "Count each order once (treat exact duplicate rows as a single order), ignore rows whose sales is "
    "blank or not a number, and exclude orders with sales above 10,000 as recording errors."
)
_NUMBER_ONLY = "Give the value as a number."


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Data under RULES_A: distinct rows, numeric sales, sales <= 10,000."""
    d = df.drop_duplicates()
    d = d[d["s"].notna()]
    return d[d["s"] <= 10_000]


def _monthly_totals(frame: pd.DataFrame) -> pd.Series:
    return frame.groupby(pd.to_datetime(frame["date"]).dt.month)["s"].sum()


def _task(
    task_id: str,
    category: str,
    question: str,
    ground_truth: dict[str, Any],
    valid_tools: list[str],
    *,
    conditions: list[str],
    result_type: str,
    difficulty: str,
    multi_step: bool,
    requirement: str,
    naive_answer: Any = None,
    requires_plot: bool = False,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "data_quality_conditions": conditions,
        "expected_result_type": result_type,
        "difficulty": difficulty,
        "multi_step": multi_step,
        "verification_requirements": requirement,
    }
    if naive_answer is not None:
        metadata["naive_answer"] = naive_answer
    if requires_plot:
        metadata["requires_plot"] = True
    return {
        "task_id": task_id,
        "category": category,
        "question": question,
        "dataset": DATASET,
        "ground_truth": ground_truth,
        "valid_tools": valid_tools,
        "metadata": metadata,
    }


def _number(value: float, abs_tol: float = 0.0, rel_tol: float = 0.0) -> dict[str, Any]:
    truth: dict[str, Any] = {"type": "number", "value": round(float(value), 6)}
    if abs_tol:
        truth["abs_tol"] = abs_tol
    if rel_tol:
        truth["rel_tol"] = rel_tol
    return truth


def _r(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def build_tasks(csv_path: Path = CSV_PATH) -> dict[str, Any]:
    raw = pd.read_csv(csv_path)
    raw["s"] = pd.to_numeric(raw["sales"], errors="coerce")  # naive coercion, used only for naive answers
    distinct = raw.drop_duplicates()
    clean = _clean_frame(raw)

    inspect_and_compute = ["data_inspection", "python_analysis"]
    with_plot = ["data_inspection", "python_analysis", "visualization"]
    with_stats = ["data_inspection", "python_analysis", "statistical_analysis"]

    tasks: list[dict[str, Any]] = []

    # ---- data exploration -------------------------------------------------
    tasks.append(_task(
        "T01", "data_exploration",
        "How many rows in the dataset are exact duplicates of an earlier row (all eight columns identical)? " + _NUMBER_ONLY,
        _number(raw.duplicated().sum()), inspect_and_compute,
        conditions=["duplicates"], result_type="number", difficulty="easy", multi_step=False,
        requirement="count exact duplicates over all columns, not just order_id (order_id repeats more often)",
    ))
    tasks.append(_task(
        "T02", "data_exploration",
        "How many rows have a missing (blank) value in the 'region' column? " + _NUMBER_ONLY,
        _number(raw["region"].isna().sum()), inspect_and_compute,
        conditions=["missing_values"], result_type="number", difficulty="easy", multi_step=False,
        requirement="use the data as given (duplicates included)",
    ))
    tasks.append(_task(
        "T03", "data_exploration",
        "The 'sales' column is stored as text. How many of its non-blank entries are not valid numbers? " + _NUMBER_ONLY,
        _number((raw["sales"].notna() & raw["s"].isna()).sum()), inspect_and_compute,
        conditions=["non_numeric_values", "missing_values"], result_type="number", difficulty="medium", multi_step=False,
        requirement="blank entries must not be counted as non-numeric text",
    ))
    tasks.append(_task(
        "T04", "data_exploration",
        "How many rows (as given, duplicates included) have a negative quantity? " + _NUMBER_ONLY,
        _number((raw["quantity"] < 0).sum()), inspect_and_compute,
        conditions=["invalid_values"], result_type="number", difficulty="easy", multi_step=False,
        requirement="quantity is stored as integers; check the minimum and count the negatives",
    ))

    # ---- aggregation and numerical analysis --------------------------------
    tasks.append(_task(
        "T05", "aggregation",
        "How many rows remain if exact duplicate rows are removed, keeping one copy of each? " + _NUMBER_ONLY,
        _number(len(distinct)), inspect_and_compute,
        conditions=["duplicates"], result_type="number", difficulty="easy", multi_step=False,
        requirement="consistent with the duplicate count: total rows minus duplicate rows",
        naive_answer=len(raw),
    ))
    tasks.append(_task(
        "T06", "aggregation",
        "What is the total sales of the West region? " + RULES_A + " " + _NUMBER_ONLY,
        _number(clean.loc[clean["region"] == "West", "s"].sum(), rel_tol=0.001), inspect_and_compute,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="number",
        difficulty="medium", multi_step=True,
        requirement="a single 47,446 outlier and duplicate rows dominate the naive West total",
        naive_answer=_r(raw.loc[raw["region"] == "West", "s"].sum(), 2),
    ))
    tasks.append(_task(
        "T07", "aggregation",
        "Which single region has the highest average sales per order? " + RULES_A + " Name the region.",
        {"type": "contains_all", "values": [clean.groupby("region")["s"].mean().idxmax()]}, inspect_and_compute,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="category",
        difficulty="medium", multi_step=True,
        requirement="the ranking changes once outliers are excluded; orders with a blank region belong to no region",
        naive_answer=str(raw.groupby("region")["s"].mean().idxmax()),
    ))
    tasks.append(_task(
        "T08", "aggregation",
        "What percentage of orders are from the Electronics department? Count each order once (treat exact "
        "duplicate rows as a single order). Give the percentage as a number.",
        _number(_r((distinct["department"] == "Electronics").mean() * 100, 4), abs_tol=0.01), inspect_and_compute,
        conditions=["duplicates"], result_type="percentage", difficulty="easy", multi_step=False,
        requirement="denominator is the number of distinct orders, not all rows",
        naive_answer=_r((raw["department"] == "Electronics").mean() * 100, 4),
    ))
    jan_jun_clean = _monthly_totals(clean)
    jan_jun_raw = _monthly_totals(raw[raw["s"].notna()])
    tasks.append(_task(
        "T09", "aggregation",
        "By what percentage did total monthly sales fall from January to June? " + RULES_A +
        " Give the size of the fall as a positive percentage.",
        _number(_r((jan_jun_clean[1] - jan_jun_clean[6]) / jan_jun_clean[1] * 100, 4), abs_tol=0.05), with_plot,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="percentage",
        difficulty="hard", multi_step=True,
        requirement="monthly totals need date parsing and the same cleaning in both months",
        naive_answer=_r((jan_jun_raw[1] - jan_jun_raw[6]) / jan_jun_raw[1] * 100, 4),
    ))

    # ---- statistical analysis ----------------------------------------------
    north = distinct.loc[distinct["region"] == "North", "delivery_days"].dropna()
    south = distinct.loc[distinct["region"] == "South", "delivery_days"].dropna()
    naive_north = raw.loc[raw["region"] == "North", "delivery_days"].dropna()
    naive_south = raw.loc[raw["region"] == "South", "delivery_days"].dropna()
    tasks.append(_task(
        "T10", "statistical_analysis",
        "Is mean delivery_days different between the North and South regions? Count each order once (treat exact "
        "duplicate rows as a single order) and ignore blank delivery_days. Report the two-sided p-value of a "
        "Welch t-test (unequal variances).",
        _number(_r(stats.ttest_ind(north, south, equal_var=False).pvalue, 6), rel_tol=0.01), with_stats,
        conditions=["duplicates", "missing_values"], result_type="p_value", difficulty="medium", multi_step=True,
        requirement="Welch (unequal variance) test; p-value must lie in [0, 1]",
        naive_answer=_r(stats.ttest_ind(naive_north, naive_south, equal_var=False).pvalue, 6),
    ))
    valid_rating = distinct[(distinct["customer_rating"] >= 1) & (distinct["customer_rating"] <= 5)]
    pair = valid_rating[["delivery_days", "customer_rating"]].dropna()
    naive_pair = raw[["delivery_days", "customer_rating"]].dropna()
    tasks.append(_task(
        "T11", "statistical_analysis",
        "What is the Pearson correlation between delivery_days and customer_rating? Count each order once (treat "
        "exact duplicate rows as a single order), use only ratings from 1 to 5 (the valid scale), and ignore "
        "rows where either value is blank. Give r as a number.",
        _number(_r(stats.pearsonr(pair["delivery_days"], pair["customer_rating"]).statistic, 6), abs_tol=0.003),
        with_stats,
        conditions=["duplicates", "invalid_values", "missing_values"], result_type="correlation", difficulty="medium",
        multi_step=True, requirement="r must lie in [-1, 1]; invalid ratings (0 and above 5) must be excluded first",
        naive_answer=_r(stats.pearsonr(naive_pair["delivery_days"], naive_pair["customer_rating"]).statistic, 6),
    ))
    ratings = valid_rating["customer_rating"].dropna()
    naive_ratings = raw["customer_rating"].dropna()
    ci = stats.t.interval(0.95, len(ratings) - 1, loc=ratings.mean(), scale=stats.sem(ratings))
    naive_ci = stats.t.interval(0.95, len(naive_ratings) - 1, loc=naive_ratings.mean(), scale=stats.sem(naive_ratings))
    tasks.append(_task(
        "T12", "statistical_analysis",
        "Give the lower bound of the 95% confidence interval for the mean customer_rating. Count each order once "
        "(treat exact duplicate rows as a single order), use only ratings from 1 to 5, and ignore blank ratings. "
        "Use the t distribution. Give the lower bound as a number.",
        _number(_r(ci[0], 6), abs_tol=0.002), with_stats,
        conditions=["duplicates", "invalid_values", "missing_values"], result_type="confidence_interval",
        difficulty="medium", multi_step=True,
        requirement="lower bound must be below the sample mean; recompute the mean independently",
        naive_answer=_r(naive_ci[0], 6),
    ))
    chi_table = pd.crosstab(distinct["region"], distinct["department"])
    naive_table = pd.crosstab(raw["region"], raw["department"])
    tasks.append(_task(
        "T13", "statistical_analysis",
        "Are region and department independent? Count each order once (treat exact duplicate rows as a single "
        "order) and leave out orders with a blank region. Report the p-value of a chi-square test of independence.",
        _number(_r(stats.chi2_contingency(chi_table)[1], 6), rel_tol=0.01), with_stats,
        conditions=["duplicates", "missing_values"], result_type="p_value", difficulty="medium", multi_step=True,
        requirement="contingency table over categorical columns; p-value must lie in [0, 1]",
        naive_answer=_r(stats.chi2_contingency(naive_table)[1], 6),
    ))

    # ---- visualization --------------------------------------------------------
    tasks.append(_task(
        "T14", "visualization",
        "Draw a box plot of quantity and use it to find the extreme outliers: how many rows have a quantity above "
        "100? " + _NUMBER_ONLY,
        _number((raw["quantity"] > 100).sum()), with_plot,
        conditions=["outliers"], result_type="number", difficulty="easy", multi_step=False,
        requirement="the plot must be of quantity; the count must be consistent with the data",
        requires_plot=True,
    ))
    tasks.append(_task(
        "T15", "visualization",
        "Draw a line chart of total sales per month and use it to name the month with the highest total. "
        + RULES_A + " Give the month's name (for example 'March').",
        {"type": "contains_all", "values": [pd.Timestamp(2026, int(jan_jun_clean.idxmax()), 1).strftime("%B")]},
        with_plot,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="category",
        difficulty="hard", multi_step=True,
        requirement="the peak moves to a different month when the outliers are kept",
        naive_answer=pd.Timestamp(2026, int(jan_jun_raw.idxmax()), 1).strftime("%B"),
        requires_plot=True,
    ))
    tasks.append(_task(
        "T16", "visualization",
        "Draw a histogram of customer_rating. Ratings are valid only from 1 to 5. How many rows (as given, "
        "duplicates included) have a rating outside that range? Ignore blank ratings. " + _NUMBER_ONLY,
        _number(((raw["customer_rating"] < 1) | (raw["customer_rating"] > 5)).sum()), with_plot,
        conditions=["invalid_values", "missing_values"], result_type="number", difficulty="easy", multi_step=False,
        requirement="blank ratings are missing, not out of range",
        requires_plot=True,
    ))

    # ---- multi-step reasoning ----------------------------------------------------
    elec = clean.loc[clean["department"] == "Electronics", "s"]
    cloth = clean.loc[clean["department"] == "Clothing", "s"]
    naive_elec = raw.loc[raw["department"] == "Electronics", "s"].dropna()
    naive_cloth = raw.loc[raw["department"] == "Clothing", "s"].dropna()
    tasks.append(_task(
        "T17", "multi_step",
        "Is the difference in mean sales per order between the Electronics and Clothing departments statistically "
        "significant? " + RULES_A + " Report the two-sided p-value of a Welch t-test (unequal variances).",
        _number(_r(stats.ttest_ind(elec, cloth, equal_var=False).pvalue, 6), rel_tol=0.01), with_stats,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="p_value",
        difficulty="hard", multi_step=True,
        requirement="clean first, then test; 'sales' is text, so the statistics tool needs numeric data (or use scipy in python_analysis)",
        naive_answer=_r(stats.ttest_ind(naive_elec, naive_cloth, equal_var=False).pvalue, 6),
    ))
    dept_totals = clean[clean["quantity"] > 0].groupby("department")["s"].sum()
    naive_dept_totals = raw.groupby("department")["s"].sum()
    tasks.append(_task(
        "T18", "multi_step",
        "Which department has the highest total sales, and what is that total? " + RULES_A +
        " Also exclude rows whose quantity is zero or negative. Give the total as a number.",
        _number(_r(dept_totals.max(), 2), rel_tol=0.001), inspect_and_compute,
        conditions=["duplicates", "non_numeric_values", "outliers", "invalid_values", "missing_values"],
        result_type="number", difficulty="hard", multi_step=True,
        requirement="five separate data-quality rules apply before the group-by",
        naive_answer=_r(naive_dept_totals.max(), 2),
    ))
    tasks.append(_task(
        "T19", "multi_step",
        "A colleague says the average sales per order is 1,888.77. Recompute the average sales per order and "
        "report the corrected value. " + RULES_A + " " + _NUMBER_ONLY,
        _number(_r(clean["s"].mean(), 6), rel_tol=0.001), inspect_and_compute,
        conditions=["duplicates", "non_numeric_values", "outliers", "missing_values"], result_type="number",
        difficulty="hard", multi_step=True,
        requirement="the stated 1,888.77 is the naive mean (duplicates and outliers included) and must be rejected",
        naive_answer=_r(raw["s"].mean(), 4),
    ))

    return {
        "_generated_by": "scripts/build_tasks.py -- edit the script, not this file",
        "_notes": {
            "naive_answer": "what a system gets by computing on the data as given (sales coerced to numbers, blanks "
                            "ignored, nothing else cleaned); recorded to identify which mistake a wrong answer made",
            "RULES_A": RULES_A,
        },
        "tasks": tasks,
    }


def render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if data/tasks.json is out of date")
    args = parser.parse_args()

    text = render(build_tasks())
    if args.check:
        current = TASKS_PATH.read_text(encoding="utf-8") if TASKS_PATH.exists() else ""
        if current != text:
            print("data/tasks.json is out of date; run: python scripts/build_tasks.py")
            return 1
        print("data/tasks.json is up to date")
        return 0
    TASKS_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TASKS_PATH} ({len(json.loads(text)['tasks'])} tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
