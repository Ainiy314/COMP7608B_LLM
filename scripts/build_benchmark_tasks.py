"""Prepare four UCI datasets and build the 40-task benchmark.

The source archives belong in ``data/public/raw/`` (download URLs and UCI
citations are listed in ``data/public/README.md``). This script writes the
four normalized CSVs, 30 public-data tasks, and the combined 40-task file.

    python scripts/build_benchmark_tasks.py
    python scripts/build_benchmark_tasks.py --check
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from build_dsbench_tasks import TASKS_PATH as DSBENCH_TASKS_PATH

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = ROOT / "data" / "public"
RAW_DIR = PUBLIC_DIR / "raw"
PUBLIC_TASKS_PATH = PUBLIC_DIR / "tasks.json"
BENCHMARK_PATH = ROOT / "data" / "benchmark_tasks.json"

DATASETS = {
    "bike": {
        "file": "data/public/bike_sharing_hour.csv",
        "source": "UCI Bike Sharing (hourly table)",
        "url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        "citation": "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894.",
        "context": "This table records hourly Capital Bikeshare rentals in 2011–2012; cnt is the total rentals in that hour, season is coded 1–4, and yr=0/1 denotes 2011/2012.",
    },
    "wine": {
        "file": "data/public/wine_quality.csv",
        "source": "UCI Wine Quality (red and white tables combined)",
        "url": "https://archive.ics.uci.edu/dataset/186/wine+quality",
        "citation": "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T.",
        "context": "This table combines Portuguese red and white Vinho Verde samples; wine_type identifies the original table, quality is the sensory score, and alcohol is percent by volume.",
    },
    "student": {
        "file": "data/public/student_performance_math.csv",
        "source": "UCI Student Performance (mathematics table)",
        "url": "https://archive.ics.uci.edu/dataset/320/student+performance",
        "citation": "Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T.",
        "context": "This table contains mathematics-course records from two Portuguese secondary schools; G1, G2 and G3 are period grades on a 0–20 scale, and studytime is coded 1–4.",
    },
    "bank": {
        "file": "data/public/bank_marketing.csv",
        "source": "UCI Bank Marketing (bank-full table)",
        "url": "https://archive.ics.uci.edu/dataset/222/bank",
        "citation": "Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.",
        "context": "Each row is a client record from a Portuguese bank's phone marketing campaign; y indicates whether the client subscribed to a term deposit.",
    },
}

for _key, _descriptor in list(DATASETS.items()):
    DATASETS[f"{_key}_quality"] = {
        **_descriptor,
        "file": f"data/public/quality/{Path(_descriptor['file']).name}",
    }


def _read_nested_csv(outer_zip: Path, inner_zip_name: str, csv_name: str, **kwargs: Any) -> pd.DataFrame:
    with zipfile.ZipFile(outer_zip) as outer:
        inner_bytes = outer.read(inner_zip_name)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        return pd.read_csv(io.BytesIO(inner.read(csv_name)), **kwargs)


def prepare_datasets(*, write: bool = True) -> dict[str, pd.DataFrame]:
    """Extract only the tables used by the benchmark from the source archives."""
    bike_zip = RAW_DIR / "uci_bike_sharing.zip"
    wine_zip = RAW_DIR / "uci_wine_quality.zip"
    student_zip = RAW_DIR / "uci_student_performance.zip"
    bank_zip = RAW_DIR / "uci_bank_marketing.zip"
    for path in (bike_zip, wine_zip, student_zip, bank_zip):
        if not path.is_file():
            raise FileNotFoundError(f"missing source archive: {path}")

    with zipfile.ZipFile(bike_zip) as archive:
        bike = pd.read_csv(io.BytesIO(archive.read("hour.csv")))

    with zipfile.ZipFile(wine_zip) as archive:
        red = pd.read_csv(io.BytesIO(archive.read("winequality-red.csv")), sep=";")
        white = pd.read_csv(io.BytesIO(archive.read("winequality-white.csv")), sep=";")
    red.insert(0, "wine_type", "red")
    white.insert(0, "wine_type", "white")
    wine = pd.concat([red, white], ignore_index=True)

    student = _read_nested_csv(student_zip, "student.zip", "student-mat.csv", sep=";")
    bank = _read_nested_csv(bank_zip, "bank.zip", "bank-full.csv", sep=";")

    frames = {"bike": bike, "wine": wine, "student": student, "bank": bank}
    quality = {name: frame.copy() for name, frame in frames.items()}

    # Four documented, deterministic variants make data-quality recovery part
    # of the benchmark without altering the original UCI extracts.
    quality["bike"] = pd.concat([bike, bike.iloc[[0]]], ignore_index=True)
    quality["bike"]["temp"] = quality["bike"].temp.astype("object")
    quality["bike"].loc[5, "temp"] = np.nan
    quality["bike"].loc[10, "cnt"] = 99999
    quality["bike"].loc[20, "temp"] = "not_available"

    quality["wine"] = pd.concat([wine, wine.iloc[[0]]], ignore_index=True)
    quality["wine"]["alcohol"] = quality["wine"].alcohol.astype("object")
    quality["wine"].loc[1, "alcohol"] = np.nan
    quality["wine"].loc[2, "alcohol"] = 100.0
    quality["wine"].loc[3, "alcohol"] = "unknown"

    quality["student"] = pd.concat([student, student.iloc[[0]]], ignore_index=True)
    quality["student"]["studytime"] = quality["student"].studytime.astype("object")
    quality["student"].loc[1, "G3"] = np.nan
    quality["student"].loc[2, "G3"] = 25
    quality["student"].loc[3, "studytime"] = "unknown"

    quality["bank"] = pd.concat([bank, bank.iloc[[0]]], ignore_index=True)
    quality["bank"]["campaign"] = quality["bank"].campaign.astype("object")
    quality["bank"].loc[2, "balance"] = np.nan
    quality["bank"].loc[4, "balance"] = 9999999
    quality["bank"].loc[6, "campaign"] = "unknown_count"

    for name, frame in quality.items():
        frames[f"{name}_quality"] = frame

    for key, frame in frames.items():
        destination = ROOT / DATASETS[key]["file"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = frame.to_csv(index=False, lineterminator="\n")
        if write:
            destination.write_text(expected, encoding="utf-8", newline="\n")
        elif not destination.is_file() or destination.read_text(encoding="utf-8") != expected:
            raise ValueError(f"generated dataset is out of date: {destination.relative_to(ROOT)}; rerun without --check")
    return frames


def _cleaned(frame: pd.DataFrame, column: str, low: float, high: float, *, dedupe: bool, drop_invalid: bool) -> pd.DataFrame:
    """One reading of a task that does not state its rules. A blank or
    nonnumeric value can never enter a mean, so only duplicates and out-of-range
    values are choices."""
    result = (frame.drop_duplicates() if dedupe else frame).copy()
    for name in (column, "cnt", "alcohol", "quality", "G3"):
        if name in result:
            result[name] = pd.to_numeric(result[name], errors="coerce")
    result = result.loc[result[column].notna()]
    return result.loc[result[column].between(low, high)] if drop_invalid else result


def _reading_truth(
    frame: pd.DataFrame, column: str, low: float, high: float, measure: Any, *, abs_tol: float = 0.0, rel_tol: float = 0.01
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ground truth of a rule-incomplete task. Duplicates may stay or go; a
    value outside the valid range must go. Fails if a wrong reading would pass,
    because such a task could not tell the readings apart."""
    value = {
        (dedupe, drop): float(measure(_cleaned(frame, column, low, high, dedupe=dedupe, drop_invalid=drop)))
        for dedupe in (True, False)
        for drop in (True, False)
    }
    right = [value[True, True], value[False, True]]
    wrong = [value[True, False], value[False, False]]
    for bad in wrong:
        for good in right:
            if abs(bad - good) <= max(abs_tol, rel_tol * abs(good)):
                raise AssertionError(f"{column}: the wrong reading {bad} passes against {good}")
    truth = {**_number(right[0], abs_tol=abs_tol, rel_tol=rel_tol), "alternatives": [round(right[1], 8)]}
    readings = {
        "acceptable": [
            {"reading": "drop exact duplicates, exclude invalid values", "value": round(right[0], 8)},
            {"reading": "keep exact duplicates, exclude invalid values", "value": round(right[1], 8)},
        ],
        "unacceptable": [
            {"reading": "drop exact duplicates, keep invalid values", "value": round(wrong[0], 8)},
            {"reading": "keep exact duplicates, keep invalid values", "value": round(wrong[1], 8)},
        ],
    }
    return truth, readings


REQUIRED_CAPABILITIES = {"visualization": ["chart"], "statistical_analysis": ["statistical_test"]}


def _number(value: float, *, abs_tol: float = 0.0, rel_tol: float = 0.01, accept_below: float | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "number", "value": round(float(value), 8)}
    if accept_below is not None:
        result["accept_below"] = accept_below
    if abs_tol:
        result["abs_tol"] = abs_tol
    if rel_tol:
        result["rel_tol"] = rel_tol
    return result


def _add(
    tasks: list[dict[str, Any]],
    task_id: str,
    category: str,
    dataset: str,
    question: str,
    ground_truth: dict[str, Any],
    valid_tools: list[str],
    *,
    difficulty: str = "medium",
    multi_step: bool = False,
    conditions: list[str] | None = None,
    readings: dict[str, Any] | None = None,
) -> None:
    source = DATASETS[dataset]
    tasks.append({
        "task_id": task_id,
        "category": category,
        "question": f"{source['context']} {question}",
        "dataset": source["file"],
        "ground_truth": ground_truth,
        "valid_tools": valid_tools,
        "required_capabilities": REQUIRED_CAPABILITIES.get(category, []),
        "metadata": {
            "source": source["source"],
            "source_url": source["url"],
            "citation": source["citation"],
            "license": "CC BY 4.0",
            "data_quality_conditions": conditions or [],
            "expected_result_type": ground_truth["type"],
            "difficulty": difficulty,
            "multi_step": multi_step,
            "rule_type": "incomplete" if readings else "explicit",
            **({"readings": readings} if readings else {}),
        },
    })


def build_public_tasks(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    bike, wine, student, bank = (frames[name] for name in ("bike", "wine", "student", "bank"))
    bike_q, wine_q, student_q, bank_q = (frames[f"{name}_quality"] for name in ("bike", "wine", "student", "bank"))
    data_tools = ["data_inspection", "python_analysis"]
    sql_tools = [*data_tools, "sql_analysis"]
    stats_tools = ["data_inspection", "python_analysis", "statistical_analysis"]
    plot_tools = ["data_inspection", "python_analysis", "visualization"]
    tasks: list[dict[str, Any]] = []

    # Seven data-exploration tasks; with DSBench's D06 these make eight.
    _add(tasks, "U01", "data_exploration", "bike_quality", "The evaluation copy contains one deliberately duplicated exact row. Remove exact duplicate rows first. How many hourly records are from 2012 (yr=1)?", _number((bike_q.drop_duplicates().yr == 1).sum(), rel_tol=0), sql_tools, difficulty="easy", conditions=["injected_duplicates"])
    invalid_temp = pd.to_numeric(bike_q.temp, errors="coerce").isna().sum()
    _add(tasks, "U02", "data_exploration", "bike_quality", "How many records have a missing or nonnumeric temp value?", _number(invalid_temp, rel_tol=0), data_tools, difficulty="easy", conditions=["injected_missing_values", "injected_wrong_type"])
    red_kept = int((wine_q.wine_type == "red").sum())
    _add(tasks, "U03", "data_exploration", "wine_quality", "How many red-wine samples are in the combined table?", {**_number(wine_q.drop_duplicates().loc[lambda f: f.wine_type == "red"].shape[0], rel_tol=0), "alternatives": [red_kept]}, sql_tools, difficulty="easy", conditions=["injected_duplicates"], readings={"acceptable": [{"reading": "drop exact duplicates", "value": int(wine_q.drop_duplicates().wine_type.eq("red").sum())}, {"reading": "keep exact duplicates as separate samples", "value": red_kept}], "unacceptable": []})
    invalid_alcohol = pd.to_numeric(wine_q.alcohol, errors="coerce").isna().sum()
    _add(tasks, "U04", "data_exploration", "wine_quality", "How many alcohol values are missing or nonnumeric?", _number(invalid_alcohol, rel_tol=0), data_tools, difficulty="easy", conditions=["injected_missing_values", "injected_wrong_type"])
    numeric_studytime = pd.to_numeric(student_q.studytime, errors="coerce")
    _add(tasks, "U05", "data_exploration", "student_quality", "The evaluation copy contains one exact duplicate row and one nonnumeric studytime token. Remove exact duplicates and coerce invalid studytime values to missing. How many students report studytime 3 or 4?", _number(numeric_studytime.loc[student_q.drop_duplicates().index].isin([3, 4]).sum(), rel_tol=0), data_tools, difficulty="easy", conditions=["injected_duplicates", "injected_wrong_type"])
    numeric_grade_q = pd.to_numeric(student_q.G3, errors="coerce")
    _add(tasks, "U06", "data_exploration", "student_quality", "Count the nonmissing numeric G3 values outside the valid 0–20 range.", _number((numeric_grade_q.notna() & ~numeric_grade_q.between(0, 20)).sum(), rel_tol=0), data_tools, difficulty="easy", conditions=["injected_missing_values", "injected_invalid_values"])
    _add(tasks, "U07", "data_exploration", "bank_quality", "The evaluation copy contains one deliberately duplicated exact row. Remove exact duplicate rows first. How many clients subscribed to a term deposit (y=yes)?", _number((bank_q.drop_duplicates().y == "yes").sum(), rel_tol=0), sql_tools, difficulty="easy", conditions=["injected_duplicates"])

    # Four aggregation tasks; D01, D02, D07 and D09 supply the other four.
    bike_clean_q = bike_q.drop_duplicates().loc[lambda f: f.cnt <= 10000]
    season_mean = bike_clean_q.groupby("season").cnt.mean()
    _add(tasks, "U08", "aggregation", "bike_quality", "The evaluation copy has an exact duplicate row and one injected cnt outlier (99999). Remove exact duplicates and exclude cnt values above 10000. Which season code has the highest mean hourly rental count?", {"type": "contains_all", "values": [str(int(season_mean.idxmax()))]}, data_tools, conditions=["injected_duplicates", "injected_outliers"])
    wine_numeric = wine_q.drop_duplicates().copy()
    wine_numeric["alcohol"] = pd.to_numeric(wine_numeric.alcohol, errors="coerce")
    wine_numeric = wine_numeric.loc[wine_numeric.alcohol.between(0, 25)]
    wine_gap = wine_numeric.loc[wine_numeric.wine_type == "white", "alcohol"].mean() - wine_numeric.loc[wine_numeric.wine_type == "red", "alcohol"].mean()
    _add(tasks, "U09", "aggregation", "wine_quality", "The evaluation copy has an exact duplicate, a blank and a nonnumeric alcohol value, and an injected alcohol outlier of 100. Remove exact duplicates, coerce alcohol to numeric, and keep only alcohol in [0,25]. By how many percentage points is mean alcohol higher in white wine than red wine? Report white minus red.", _number(wine_gap, abs_tol=0.02), data_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_wrong_type", "injected_outliers"])
    student_clean = student_q.drop_duplicates().copy()
    student_clean["G3"] = pd.to_numeric(student_clean.G3, errors="coerce")
    student_clean = student_clean.loc[student_clean.G3.between(0, 20)]
    school_means = student_clean.groupby("school").G3.mean()
    truth, readings = _reading_truth(student_q, "G3", 0, 20, lambda f: f.loc[f.school == "GP", "G3"].mean() - f.loc[f.school == "MS", "G3"].mean(), abs_tol=0.01)
    _add(tasks, "U10", "aggregation", "student_quality", "What is the difference in mean final math grade (G3), GP minus MS?", truth, data_tools, multi_step=True, conditions=["injected_duplicates", "injected_missing_values", "injected_invalid_values"], readings=readings)
    bank_clean = bank_q.drop_duplicates()
    truth, readings = _reading_truth(bank_q, "balance", -1000000, 1000000, lambda f: f.loc[f.y == "yes", "balance"].mean() - f.loc[f.y == "no", "balance"].mean())
    _add(tasks, "U11", "aggregation", "bank_quality", "What is the difference in mean balance between subscribed and non-subscribed clients (y=yes minus y=no)?", truth, sql_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_outliers"], readings=readings)

    # Eight inferential tasks.
    _add(tasks, "U12", "statistical_analysis", "bike", "Report the Pearson correlation coefficient between temp and cnt.", _number(stats.pearsonr(bike.temp, bike.cnt).statistic, abs_tol=0.003), stats_tools)
    truth, readings = _reading_truth(bike_q, "cnt", 0, 10000, lambda f: stats.ttest_ind(f.loc[f.workingday == 1, "cnt"], f.loc[f.workingday == 0, "cnt"], equal_var=False).pvalue, rel_tol=0.05)
    _add(tasks, "U13", "statistical_analysis", "bike_quality", "Report the two-sided p-value of a Welch t-test comparing mean cnt on working days and non-working days.", truth, stats_tools, conditions=["injected_duplicates", "injected_outliers"], readings=readings)
    truth, readings = _reading_truth(wine_q, "alcohol", 0, 25, lambda f: stats.pearsonr(f.alcohol, f.quality).statistic, abs_tol=0.003)
    _add(tasks, "U14", "statistical_analysis", "wine_quality", "Report the Pearson correlation coefficient between alcohol and quality across both wine types.", truth, stats_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_wrong_type", "injected_outliers"], readings=readings)
    red_quality = wine.loc[wine.wine_type == "red", "quality"]
    white_quality = wine.loc[wine.wine_type == "white", "quality"]
    _add(tasks, "U15", "statistical_analysis", "wine", "Report the two-sided p-value of a Welch t-test comparing mean quality for red and white wine.", _number(stats.ttest_ind(red_quality, white_quality, equal_var=False).pvalue, abs_tol=0.00001, accept_below=0.001), stats_tools)
    student_clean["studytime"] = pd.to_numeric(student_clean.studytime, errors="coerce")
    female = student_clean.loc[student_clean.sex == "F", "G3"]
    male = student_clean.loc[student_clean.sex == "M", "G3"]
    truth, readings = _reading_truth(student_q, "G3", 0, 20, lambda f: stats.ttest_ind(f.loc[f.sex == "F", "G3"], f.loc[f.sex == "M", "G3"], equal_var=False).pvalue, abs_tol=0.00001)
    _add(tasks, "U16", "statistical_analysis", "student_quality", "Report the two-sided p-value of a Welch t-test comparing mean G3 for female and male students.", truth, stats_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_invalid_values"], readings=readings)
    _add(tasks, "U17", "statistical_analysis", "student", "Report the Pearson correlation coefficient between G1 and G3.", _number(stats.pearsonr(student.G1, student.G3).statistic, abs_tol=0.003), stats_tools)
    bank_clean = bank_q.drop_duplicates()
    yes_age = bank_clean.loc[bank_clean.y == "yes", "age"]
    no_age = bank_clean.loc[bank_clean.y == "no", "age"]
    _add(tasks, "U18", "statistical_analysis", "bank_quality", "The evaluation copy contains one exact duplicate contact. Remove exact duplicates first. Report the two-sided p-value of a Welch t-test comparing mean age for subscribed and non-subscribed clients.", _number(stats.ttest_ind(yes_age, no_age, equal_var=False).pvalue, rel_tol=0.05), stats_tools, conditions=["injected_duplicates"])
    contingency = pd.crosstab(bank_clean.housing, bank_clean.y)
    _add(tasks, "U19", "statistical_analysis", "bank_quality", "The evaluation copy contains one exact duplicate contact. Remove exact duplicates first, then report the p-value of a chi-square test of independence between housing-loan status and subscription (y).", _number(stats.chi2_contingency(contingency)[1], abs_tol=0.00001, accept_below=0.001), stats_tools, multi_step=True, conditions=["injected_duplicates"])

    # Eight visualization tasks, scored from the run's visualization calls
    # (chart kind, columns in the tool's own terms, and the plotted data that
    # shows whether the stated cleaning happened) plus any asked-for conclusion.
    def chart(description: str, spec: dict[str, str], expect: dict[str, float] | None = None, values: list[str] | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {"type": "chart", "description": description, "chart": spec}
        if expect:
            result["expect"] = {k: round(float(v), 6) if k == "y_max" else int(v) for k, v in expect.items()}
        if values:
            result["values"] = values
        return result

    hourly = bike_clean_q.groupby("hr").cnt.mean()
    wine_plot = wine_q.drop_duplicates().copy()
    wine_plot["alcohol"] = pd.to_numeric(wine_plot.alcohol, errors="coerce")
    wine_plot = wine_plot.loc[wine_plot.alcohol.between(0, 25)]
    grades_plot = student_q.drop_duplicates().copy()
    grades_plot["G3"] = pd.to_numeric(grades_plot.G3, errors="coerce")
    grades_plot["absences"] = pd.to_numeric(grades_plot.absences, errors="coerce")
    grades_plot = grades_plot.loc[grades_plot.G3.between(0, 20)].dropna(subset=["absences"])
    age_band = int(bank.age.floordiv(10).mul(10).value_counts().idxmax())
    _add(tasks, "U20", "visualization", "bike_quality", "The evaluation copy has an exact duplicate and one injected cnt outlier (99999). Remove exact duplicates and exclude cnt above 10000. Create a line chart of mean cnt by hr, with hr on x and mean cnt on y. Briefly describe the peak hour.", chart("After removing the duplicate and cnt>10000, line chart with x=hr, y=mean(cnt), 24 hourly values; verify axes and that the description agrees with the plotted peak hour.", {"kind": "line", "x": "hr", "y": "cnt"}, {"n": 24, "y_max": hourly.max()}, [str(int(hourly.idxmax()))]), plot_tools, conditions=["injected_duplicates", "injected_outliers"])
    _add(tasks, "U21", "visualization", "bike", "Create a box plot of cnt grouped by season, with season on x and cnt on y.", chart("Box plot with x=season, y=cnt, four season groups; verify labels and that the plotted distributions match the data.", {"kind": "box", "x": "cnt", "group_by": "season"}, {"n_groups": bike.season.nunique()}), plot_tools)
    _add(tasks, "U22", "visualization", "wine_quality", "The evaluation copy contains one exact duplicate, missing and nonnumeric alcohol values, and alcohol=100 as an injected outlier. Remove duplicates, coerce alcohol to numeric, and keep alcohol in [0,25]. Create a scatter plot with alcohol on x and quality on y.", chart("After the stated cleaning, scatter plot with x=alcohol and y=quality, one point per retained sample; verify filters and axes.", {"kind": "scatter", "x": "alcohol", "y": "quality"}, {"n": wine_plot.quality.notna().sum()}), plot_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_wrong_type", "injected_outliers"])
    _add(tasks, "U23", "visualization", "wine_quality", "The evaluation copy contains one exact duplicate and invalid alcohol values. Remove duplicates, coerce alcohol to numeric, and keep alcohol in [0,25]. Create side-by-side box plots of alcohol by wine_type, with wine_type on x and alcohol on y.", chart("After the stated cleaning, two box plots for red and white wine; verify grouping and axis assignments.", {"kind": "box", "x": "alcohol", "group_by": "wine_type"}, {"n_groups": 2}), plot_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_wrong_type", "injected_outliers"])
    student_plot = student_clean.dropna(subset=["studytime"]).loc[lambda f: f.studytime.isin([1, 2, 3, 4])]
    _add(tasks, "U24", "visualization", "student_quality", "The evaluation copy has a duplicate, missing/invalid G3 values, and a nonnumeric studytime token. Remove duplicates, coerce numeric fields, keep G3 in [0,20] and studytime in [1,4]. Create box plots of G3 grouped by studytime, with studytime on x and G3 on y.", chart("After the stated cleaning, four studytime groups; verify x=studytime, y=G3, and the grade scale.", {"kind": "box", "x": "G3", "group_by": "studytime"}, {"n_groups": 4}), plot_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_invalid_values", "injected_wrong_type"])
    _add(tasks, "U25", "visualization", "student_quality", "The evaluation copy has a duplicate and invalid/missing G3 values. Remove duplicates, coerce G3 to numeric, and keep only grades in [0,20]. Create a scatter plot of absences versus G3, with absences on x and G3 on y.", chart("After the stated cleaning, scatter plot with x=absences and y=G3; verify axes and one point per retained student.", {"kind": "scatter", "x": "absences", "y": "G3"}, {"n": len(grades_plot)}), plot_tools, conditions=["injected_duplicates", "injected_missing_values", "injected_invalid_values"])
    _add(tasks, "U26", "visualization", "bank_quality", "The evaluation copy contains one exact duplicate contact. Remove exact duplicates. Create a bar chart of subscription rate (percentage y=yes) by job, with job on x and rate on y.", chart("After deduplication, one bar per job; rates are the within-job share of y=yes. Verify denominator and axes.", {"kind": "bar", "group_by": "job"}, {"n_groups": bank_q.job.nunique()}), plot_tools, multi_step=True, conditions=["injected_duplicates"])
    _add(tasks, "U27", "visualization", "bank", "Create a histogram of client age. Which ten-year age band (for example 20-29 or 30-39) contains the most clients?", chart("Histogram with x=age; the answer names the ten-year age band with the most clients.", {"kind": "histogram", "x": "age"}, None, [f"{age_band}-{age_band + 9}", f"{age_band}s"]), plot_tools)

    # Three multi-step tasks; D03-D05, D08 and D10 supply the other five.
    def season_spread(frame: pd.DataFrame) -> float:
        means = frame.loc[frame.yr == 0].groupby("season").cnt.mean()
        return (means.max() - means.min()) / means.min() * 100

    truth, readings = _reading_truth(bike_q, "cnt", 0, 10000, season_spread, abs_tol=0.05)
    _add(tasks, "U28", "multi_step", "bike_quality", "For 2011 only, compute mean hourly cnt by season, rank the seasons, then report by what percent the highest season's mean exceeds the lowest season's mean.", truth, data_tools, difficulty="hard", multi_step=True, conditions=["injected_duplicates", "injected_outliers"], readings=readings)
    top_job = lambda frame: frame.groupby("job").balance.mean().idxmax()
    job_readings = {key: top_job(_cleaned(bank_q, "balance", -1000000, 1000000, dedupe=key[0], drop_invalid=key[1])) for key in [(True, True), (False, True), (True, False)]}
    if job_readings[True, True] != job_readings[False, True] or job_readings[True, True] == job_readings[True, False]:
        raise AssertionError(f"U29 no longer separates the readings: {job_readings}")
    _add(tasks, "U29", "multi_step", "bank_quality", "Compute mean balance for each job group and rank the groups. Which job group has the highest mean balance? Give the job label.", {"type": "categorical", "values": [str(job_readings[True, True])]}, sql_tools, difficulty="hard", multi_step=True, conditions=["injected_duplicates", "injected_missing_values", "injected_outliers"], readings={"acceptable": [{"reading": "exclude the invalid balance", "value": str(job_readings[True, True])}], "unacceptable": [{"reading": "keep the invalid balance", "value": str(job_readings[True, False])}]})
    prior_success = bank_clean.loc[(bank_clean.poutcome == "success") & (bank_clean.y == "yes")]
    best_job = prior_success.job.value_counts().idxmax()
    _add(tasks, "U30", "multi_step", "bank_quality", "The evaluation copy contains one exact duplicate contact. Remove exact duplicates. Among clients whose previous campaign outcome was success, which job group has the most current y=yes subscriptions? Give the job label.", {"type": "contains_all", "values": [str(best_job)]}, sql_tools, difficulty="hard", multi_step=True, conditions=["injected_duplicates"])

    counts = Counter(task["category"] for task in tasks)
    expected = {"data_exploration": 7, "aggregation": 4, "statistical_analysis": 8, "visualization": 8, "multi_step": 3}
    if counts != expected:
        raise AssertionError(f"public task category counts changed: {dict(counts)}")
    return {
        "_generated_by": "scripts/build_benchmark_tasks.py -- edit the script, not this file",
        "_notes": {
            "source": "30 manually written tasks over four UCI datasets; all adapted data and task wording are attributed in metadata.",
            "license": "UCI lists each source dataset under CC BY 4.0; see data/public/README.md for citations and source archives.",
            "rule_incomplete": "U03, U10, U11, U13, U14, U16, U28 and U29 do not state their cleaning rules; metadata.readings lists each acceptable and unacceptable reading. Accepted readings need review by a group member.",
            "chart_scoring": "U20-U27 are scored from the visualization calls: chart kind, columns, the plotted data (cleaning), and any asked-for conclusion.",
        },
        "tasks": tasks,
    }


def _render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_all(frames: dict[str, pd.DataFrame]) -> tuple[str, str]:
    public_payload = build_public_tasks(frames)
    dsbench_payload = json.loads(DSBENCH_TASKS_PATH.read_text(encoding="utf-8"))
    combined = {
        "_generated_by": "scripts/build_benchmark_tasks.py -- edit task generators, not this file",
        "_notes": {
            "composition": "40 tasks: 10 answer-checked DSBench adaptations plus 30 manually written tasks from four UCI CC BY 4.0 datasets.",
            "dsbench": "Original benchmark archives are in data/dsbench/raw (third-party, research use only); adapted tasks are generated by scripts/build_dsbench_tasks.py.",
            "public_data": "See data/public/README.md for UCI download URLs, citations, licenses and preparation instructions.",
            "chart_scoring": "U20-U27 are scored from the visualization calls: chart kind, columns, the plotted data (cleaning), and any asked-for conclusion.",
        },
        "tasks": [*dsbench_payload["tasks"], *public_payload["tasks"]],
    }
    if len(combined["tasks"]) != 40:
        raise AssertionError(f"expected 40 benchmark tasks, got {len(combined['tasks'])}")
    if len({task["task_id"] for task in combined["tasks"]}) != 40:
        raise AssertionError("benchmark task ids are not unique")
    category_counts = Counter(task["category"] for task in combined["tasks"])
    if category_counts != {name: 8 for name in ("data_exploration", "aggregation", "statistical_analysis", "visualization", "multi_step")}:
        raise AssertionError(f"expected 8 tasks in each implemented category, got {dict(category_counts)}")
    quality_count = sum(bool(task.get("metadata", {}).get("data_quality_conditions")) for task in combined["tasks"])
    if quality_count < 18:
        raise AssertionError(f"proposal calls for about 18 tasks with data-quality issues; found {quality_count}")
    return _render(public_payload), _render(combined)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if generated CSVs or task files are stale")
    args = parser.parse_args()

    frames = prepare_datasets(write=not args.check)
    public_text, benchmark_text = build_all(frames)
    outputs = {PUBLIC_TASKS_PATH: public_text, BENCHMARK_PATH: benchmark_text}
    stale = []
    for path, expected in outputs.items():
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != expected:
            stale.append(path)
            if not args.check:
                path.write_text(expected, encoding="utf-8", newline="\n")
    if args.check and stale:
        print("out of date: " + ", ".join(str(path.relative_to(ROOT)) for path in stale))
        return 1
    print("30 public tasks and 40 combined tasks ready; categories are balanced 8 each.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
