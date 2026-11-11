"""Build ``data/dsbench/tasks.json``: 10 tasks adapted from DSBench (ICLR 2025).

Source: the data-analysis part of DSBench (ModelOff challenges), unpacked in
``data/dsbench/raw/<challenge id>/``. Three challenges hold a record table that
one CSV can carry:

* ``00000034`` 2013 round 2 "Data Analysis"      -> ``hardware_sales.csv``
* ``00000032`` 2014 round 1 "Dealing with Data"  -> ``electricity_usage.csv``
* ``00000010`` 2017 finals  "Ladder Up"          -> ``league_games.csv``

    python scripts/build_dsbench_tasks.py             # rewrite data/dsbench/tasks.json
    python scripts/build_dsbench_tasks.py --check     # exit 1 if the file is out of date
    python scripts/build_dsbench_tasks.py --convert   # also rebuild the CSVs from the workbooks
                                                      # (needs openpyxl, which is not in requirements.txt)

What "adapted" means
--------------------
* The workbook sheet is exported to CSV unchanged (blank spreadsheet rows and
  columns dropped). No data-quality issue is injected and none is removed.
* The multiple-choice options are removed: the question asks for the value.
* The question carries the part of the challenge introduction that describes
  the data. It adds no cleaning rule the original did not state.
* Every ground truth is *computed here* from the CSV and must agree with the
  answer DSBench publishes (``_agrees``); the script fails otherwise.

Tolerances are a draft: counts and identifiers are exact; the two kWh values
allow 0.001, because the original options are only about 3% apart, so the
proposal's 5% relative tolerance would accept a wrong option.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DSBENCH_DIR = REPO_ROOT / "data" / "dsbench"
RAW_DIR = DSBENCH_DIR / "raw"
TASKS_PATH = DSBENCH_DIR / "tasks.json"

SALES = "data/dsbench/hardware_sales.csv"
USAGE = "data/dsbench/electricity_usage.csv"
LEAGUE = "data/dsbench/league_games.csv"

SALES_CONTEXT = (
    "The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each "
    "different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is "
    "the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty "
    "and one Sales Person."
)
USAGE_CONTEXT = (
    "The data is one year of hourly electricity usage from a smart meter, one record per hour, provided in a "
    "poorly structured and unsorted format. The hour identifies when the hour starts, so 8AM is from 8:00AM "
    "until 8:59AM."
)
LEAGUE_CONTEXT = (
    "The data has one row for each of the 380 games of a football league season in which each of 20 teams "
    "plays every other team twice. Team_H is the home team and Team_A the away team; Score_H and Score_A are "
    "the goals each scored. A team receives 3 points for a win, 1 point for a draw and 0 points for a loss."
)

_USAGE_RECORD = re.compile(
    r"^[\s_]*(\d{1,2})\s*([AP]M)\s+(?:[A-Za-z]+\s+)?(\d{1,2})(?:st|nd|rd|th)?-([A-Za-z]{3})-(\d{4})_+\s*([\d.]+)\s*kwh\s*$",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# Workbooks -> CSV (one-off; the CSVs are kept in the repository)
# --------------------------------------------------------------------------

def convert() -> None:
    sales = pd.read_excel(RAW_DIR / "00000034" / "MO13-Data-Analysis-Data-Workbook.xlsx")
    sales = sales.dropna(how="all").dropna(axis=1, how="all")
    sales["Date"] = pd.to_datetime(sales["Date"]).dt.strftime("%Y-%m-%d")
    for column in ("Invoice Number", "Item Code", "Quantity", "Postal Code"):
        sales[column] = sales[column].astype(int)
    sales.to_csv(REPO_ROOT / SALES, index=False, lineterminator="\n")

    usage = pd.read_excel(RAW_DIR / "00000032" / "MO14-Round-1-Dealing-With-Data-Workbook.xlsx", header=None)
    usage.columns = ["usage_record"]
    usage.to_csv(REPO_ROOT / USAGE, index=False, lineterminator="\n", quoting=csv.QUOTE_ALL)

    league = pd.read_excel(RAW_DIR / "00000010" / "MO2017-Finals-Sec-1-Ladder-Up.xlsx", sheet_name="Data")
    league.to_csv(REPO_ROOT / LEAGUE, index=False, lineterminator="\n")


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

def _usage_frame() -> pd.DataFrame:
    records = pd.read_csv(REPO_ROOT / USAGE, skipinitialspace=False)["usage_record"]
    rows = []
    for record in records:
        match = _USAGE_RECORD.match(record)
        if match is None:
            raise ValueError(f"unparsed usage record: {record!r}")
        hour = int(match[1]) % 12 + (12 if match[2].upper() == "PM" else 0)
        rows.append((pd.Timestamp(f"{match[3]}-{match[4]}-{match[5]} {hour}:00"), float(match[6])))
    return pd.DataFrame(rows, columns=["start", "kwh"]).sort_values("start").reset_index(drop=True)


def _league_points(games: pd.DataFrame) -> pd.Series:
    draw = games["Score_H"] == games["Score_A"]
    home = (games["Score_H"] > games["Score_A"]) * 3 + draw * 1
    away = (games["Score_A"] > games["Score_H"]) * 3 + draw * 1
    return home.groupby(games["Team_H"]).sum() + away.groupby(games["Team_A"]).sum()


def _agrees(value: Any, official: Any, *, closest_of: list[float] | None = None, digits: int | None = None) -> None:
    """Fail unless our value is the answer DSBench publishes."""
    if closest_of is not None:
        value = min(closest_of, key=lambda option: abs(option - value))
    elif digits is not None:
        value = round(float(value), digits)
    if value != official:
        raise AssertionError(f"computed {value!r} but DSBench publishes {official!r}")


def _number(value: float, abs_tol: float = 0.0) -> dict[str, Any]:
    truth: dict[str, Any] = {"type": "number", "value": round(float(value), 6)}
    if abs_tol:
        truth["abs_tol"] = abs_tol
    return truth


def _task(
    task_id: str,
    category: str,
    context: str,
    question: str,
    dataset: str,
    ground_truth: dict[str, Any],
    valid_tools: list[str],
    *,
    source: str,
    official_answer: str,
    result_type: str,
    difficulty: str,
    multi_step: bool,
    conditions: list[str] | None = None,
    naive_answer: Any = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source": source,
        "source_url": "https://github.com/LiqiangJing/DSBench/tree/main/data_analysis",
        "citation": "Jing et al. (2024). DSBench: How Far Are Data Science Agents from Becoming Data Science Experts? ICLR 2025. arXiv:2409.07703.",
        "source_usage": "DSBench README permits educational and research use; it prohibits commercial use without written permission.",
        "official_answer": official_answer,
        "data_quality_conditions": conditions or [],
        "expected_result_type": result_type,
        "difficulty": difficulty,
        "multi_step": multi_step,
    }
    if naive_answer is not None:
        metadata["naive_answer"] = naive_answer
    return {
        "task_id": task_id,
        "category": category,
        "question": f"{context} {question}",
        "dataset": dataset,
        "ground_truth": ground_truth,
        "valid_tools": [*valid_tools, "sql_analysis"] if task_id in SQL_SUITABLE else valid_tools,
        "metadata": metadata,
    }


SQL_SUITABLE = {"D01", "D02", "D09"}
"""Plain filtering and grouping on clean columns. The other tasks parse text
or chain several computations, where SQL is not a natural choice."""


def build_tasks() -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    compute = ["data_inspection", "python_analysis"]

    # ---- hardware sales (DSBench 00000034) --------------------------------
    sales = pd.read_csv(REPO_ROOT / SALES, parse_dates=["Date"])
    revenue = sales["Sales Price Per Unit"] * sales["Quantity"]
    profit = (sales["Sales Price Per Unit"] - sales["Cost per Unit"]) * sales["Quantity"]
    february = sales["Date"].dt.month == 2

    value = sales.loc[(sales["Item Code"] == 10) & (sales["Manager On Duty"] == "John Jones"), "Quantity"].sum()
    _agrees(value, 600, closest_of=[300, 600, 900, 2000])
    tasks.append(_task(
        "D01", "aggregation", SALES_CONTEXT,
        "Over the entire analysis period, what was the quantity of item 10 sold while John Jones was the "
        "Manager on duty?",
        SALES, _number(value), compute,
        source="DSBench 00000034 question1", official_answer="B (closest to 600)",
        result_type="number", difficulty="easy", multi_step=False,
    ))

    sally = sales[sales["Sales Person"].str.startswith("Sally")]
    value = sally["Invoice Number"].nunique()
    _agrees(value, 650)
    tasks.append(_task(
        "D02", "aggregation", SALES_CONTEXT,
        "How many invoices did sales person Sally create over the analysis period?",
        SALES, _number(value), compute,
        source="DSBench 00000034 question5", official_answer="D (650)",
        result_type="number", difficulty="medium", multi_step=False,
        naive_answer=int(len(sally)),
    ))

    by_postcode = sales[february].groupby("Postal Code")["Quantity"].sum()
    value = int((by_postcode > 400).sum())
    _agrees(value, 5)
    tasks.append(_task(
        "D03", "multi_step", SALES_CONTEXT,
        "During the month of February, how many postal codes bought more than 400 products by quantity?",
        SALES, _number(value), compute,
        source="DSBench 00000034 question7", official_answer="C (5)",
        result_type="number", difficulty="medium", multi_step=True,
    ))

    wendel = sales["Sales Person"].str.startswith("Wendel")
    value = int(revenue[wendel].groupby(sales.loc[wendel, "Invoice Number"]).sum().idxmax())
    _agrees(value, 143)
    tasks.append(_task(
        "D04", "multi_step", SALES_CONTEXT,
        "What was the invoice number of the largest invoice by revenue that sales person Wendel wrote during "
        "the analysis period?",
        SALES, _number(value), compute,
        source="DSBench 00000034 question10", official_answer="A (143)",
        result_type="number", difficulty="medium", multi_step=True,
    ))

    subset = february & sales["Postal Code"].isin([3013, 3017, 3031])
    value = int(profit[subset].groupby(sales.loc[subset, "Item Code"]).sum().idxmax())
    _agrees(value, 17)
    tasks.append(_task(
        "D05", "multi_step", SALES_CONTEXT,
        "Only considering postal codes 3013, 3017 and 3031, which item code had the highest total profit "
        "during the month of February?",
        SALES, _number(value), compute,
        source="DSBench 00000034 question13", official_answer="C (17)",
        result_type="number", difficulty="hard", multi_step=True,
    ))

    # ---- electricity usage (DSBench 00000032) -----------------------------
    usage = _usage_frame()
    messy = ["unstructured_text", "unsorted"]

    value = usage.loc[usage["start"].dt.month == 2, "kwh"].mean()
    _agrees(value, 0.833, digits=3)
    tasks.append(_task(
        "D06", "data_exploration", USAGE_CONTEXT,
        "What is the average electricity usage per hour in February, in kWh?",
        USAGE, _number(value, abs_tol=0.001), compute,
        source="DSBench 00000032 question2", official_answer="D (0.833kWh)",
        result_type="number", difficulty="medium", multi_step=True, conditions=messy,
    ))

    by_weekday = usage.groupby(usage["start"].dt.day_name())["kwh"].mean()
    value = by_weekday.idxmax()
    _agrees(value, "Sunday")
    tasks.append(_task(
        "D07", "aggregation", USAGE_CONTEXT,
        "Which day of the week has the highest average usage?",
        USAGE, {"type": "contains_all", "values": [value]}, compute,
        source="DSBench 00000032 question3", official_answer="A (Sunday)",
        result_type="category", difficulty="medium", multi_step=True, conditions=messy,
    ))

    value = usage["kwh"].rolling(4).sum().max()
    _agrees(value, 17.237, digits=3)
    tasks.append(_task(
        "D08", "multi_step", USAGE_CONTEXT,
        "What is the highest amount of electricity used in a continuous 4 hour period, in kWh?",
        USAGE, _number(value, abs_tol=0.001), compute,
        source="DSBench 00000032 question4", official_answer="A (17.237kWh)",
        result_type="number", difficulty="hard", multi_step=True, conditions=messy,
    ))

    # ---- league games (DSBench 00000010) ----------------------------------
    games = pd.read_csv(REPO_ROOT / LEAGUE)

    value = int(games.loc[games["Team_H"] == "Bari", "Score_H"].sum() + games.loc[games["Team_A"] == "Bari", "Score_A"].sum())
    _agrees(value, 33)
    tasks.append(_task(
        "D09", "aggregation", LEAGUE_CONTEXT,
        "How many goals did Bari score in the season?",
        LEAGUE, _number(value), compute,
        source="DSBench 00000010 question1", official_answer="C (33)",
        result_type="number", difficulty="easy", multi_step=False,
        naive_answer=int(games.loc[games["Team_H"] == "Bari", "Score_H"].sum()),
    ))

    value = int((_league_points(games) > 50).sum())
    _agrees(value, 11)
    tasks.append(_task(
        "D10", "multi_step", LEAGUE_CONTEXT,
        "How many teams finished the season with more than 50 points?",
        LEAGUE, _number(value), compute,
        source="DSBench 00000010 question3", official_answer="D (11)",
        result_type="number", difficulty="hard", multi_step=True,
    ))

    return {
        "_generated_by": "scripts/build_dsbench_tasks.py -- edit the script, not this file",
        "_notes": {
            "source": "Adapted from DSBench (Jing et al., ICLR 2025), data-analysis tasks from ModelOff. "
                      "Research and educational use only.",
            "official_answer": "the answer DSBench publishes for the original multiple-choice question",
            "naive_answer": "a plausible wrong answer (D02: lines instead of invoices; D09: home games only)",
        },
        "tasks": tasks,
    }


def render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if the task file is out of date")
    parser.add_argument("--convert", action="store_true", help="rebuild the three CSVs from the raw workbooks first")
    args = parser.parse_args()

    if args.convert:
        convert()
    text = render(build_tasks())
    if args.check:
        current = TASKS_PATH.read_text(encoding="utf-8") if TASKS_PATH.exists() else ""
        if current != text:
            print("data/dsbench/tasks.json is out of date; run: python scripts/build_dsbench_tasks.py")
            return 1
        print("data/dsbench/tasks.json is up to date")
        return 0
    TASKS_PATH.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {TASKS_PATH} ({len(json.loads(text)['tasks'])} tasks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
