"""Data Inspection Tool (CLAUDE.md section 4.1).

Semantic responsibility: understand the shape and quality of the dataset
(schema, dtypes, missingness, duplicates, descriptive statistics, and basic
data-quality issues such as numbers stored as text, outliers and negative
values) -- implemented with pandas/numpy, but exposed as one semantic tool
rather than as separate "get dtypes" / "get missing" / "describe" tools.

It *reports* issues; whether an issue is an error to be cleaned is a
judgement the agent makes from the task (an outlier may be a real sale).
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

from tools.base import Tool, ToolResult, ToolStatus, format_number, truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState

_ASPECTS = {"overview", "schema", "missing", "duplicates", "describe", "quality"}

# A value is reported as an outlier when it lies more than this many IQRs
# beyond the quartiles ("far out" fences; 1.5 would flag ordinary skew).
_OUTLIER_IQR_MULTIPLIER = 3.0
_MIN_VALUES_FOR_OUTLIERS = 8
# A text column is "numbers stored as text" if at least this share of its
# non-blank entries parse as numbers.
_NUMERIC_TEXT_FRACTION = 0.5
_MAX_EXAMPLES = 3


class DataInspectionTool(Tool):
    name = "data_inspection"
    description = (
        "Inspect the dataset itself: column names and dtypes, missing values, "
        "duplicate rows, descriptive statistics, and a data-quality report "
        "(numbers stored as text, outliers, negative values). Use this to "
        "understand what the data looks like before computing anything, or to "
        "check a data-quality hypothesis (e.g. 'are there missing values in "
        "column X?'). It reports issues; it does not clean the data."
    )
    capabilities = [
        "schema_inspection",
        "missing_value_detection",
        "duplicate_detection",
        "descriptive_statistics",
        "data_quality_issue_detection",
        "outlier_detection",
    ]
    required_arguments: list[str] = []
    output_description = (
        "Structured summary of dataset shape, dtypes, missingness, duplicates, descriptive statistics, "
        "and a list of data-quality issues."
    )
    estimated_cost = 0.1
    expected_reliability = 0.98

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "aspect": {
                "type": "string",
                "enum": sorted(_ASPECTS),
                "default": "overview",
                "description": "Which aspect of the data to inspect ('quality' = data-quality issue report).",
            },
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "required": False,
                "description": "Restrict the inspection to these columns (default: all).",
            },
        }

    def run(self, state: "AnalysisState", aspect: str = "overview", columns: list[str] | None = None, **_: Any) -> ToolResult:
        df = state.dataframe
        if aspect not in _ASPECTS:
            return self._error(f"unknown aspect {aspect!r}, expected one of {sorted(_ASPECTS)}")

        try:
            if columns:
                missing_cols = [c for c in columns if c not in df.columns]
                if missing_cols:
                    return self._error(f"unknown columns: {missing_cols}")
                view = df[columns]
            else:
                view = df
            scope = list(columns) if columns else None  # duplicates are then over these columns only

            if aspect == "schema":
                data = {"columns": {c: str(t) for c, t in view.dtypes.items()}, "n_rows": len(view)}
                summary = f"Schema: {len(view.columns)} columns, {len(view)} rows."
            elif aspect == "missing":
                counts = view.isna().sum()
                data = {
                    "missing_counts": {c: int(n) for c, n in counts.items()},
                    "missing_fraction": {c: float(n) / len(view) if len(view) else 0.0 for c, n in counts.items()},
                    "n_rows": len(view),
                }
                n_with_missing = int((counts > 0).sum())
                summary = f"{n_with_missing} of {len(view.columns)} columns have missing values."
            elif aspect == "duplicates":
                dup_mask = view.duplicated()
                data = {"n_duplicate_rows": int(dup_mask.sum()), "n_rows": len(view)}
                if scope:
                    data["scoped_to"] = scope
                summary = f"{data['n_duplicate_rows']} duplicate rows out of {len(view)}" + (
                    f" (comparing only columns {scope}, not whole rows)." if scope else "."
                )
            elif aspect == "describe":
                numeric = view.select_dtypes(include=[np.number])
                data = {"describe": _clean_json(numeric.describe().to_dict())}
                summary = f"Descriptive statistics for {len(numeric.columns)} numeric columns."
            elif aspect == "quality":
                issues = _quality_issues(view, scope)
                data = {"n_rows": len(view), "quality_issues": issues}
                summary = f"{len(issues)} data-quality issue(s) found."
            else:  # overview
                numeric = view.select_dtypes(include=[np.number])
                issues = _quality_issues(view, scope)
                data = {
                    "n_rows": len(view),
                    "n_columns": len(view.columns),
                    "columns": {c: str(t) for c, t in view.dtypes.items()},
                    "missing_counts": {c: int(n) for c, n in view.isna().sum().items()},
                    "n_duplicate_rows": int(view.duplicated().sum()),
                    "describe": _clean_json(numeric.describe().to_dict()) if len(numeric.columns) else {},
                    "quality_issues": issues,
                }
                if scope:
                    data["scoped_to"] = scope
                summary = (
                    f"{data['n_rows']} rows, {data['n_columns']} columns; "
                    f"{sum(1 for n in data['missing_counts'].values() if n > 0)} columns with missing values; "
                    f"{data['n_duplicate_rows']} duplicate rows; {len(issues)} data-quality issue(s)."
                )

            return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)
        except Exception as exc:  # noqa: BLE001 - tool boundary: report, don't crash the agent
            return self._error(str(exc))

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        lines: list[str] = []
        if "n_rows" in data:
            shape = f"rows={data['n_rows']}"
            if "n_columns" in data:
                shape += f", columns={data['n_columns']}"
            lines.append(shape)
        if isinstance(data.get("columns"), dict):
            lines.append("dtypes: " + ", ".join(f"{c}:{t}" for c, t in list(data["columns"].items())[:40]))
        if isinstance(data.get("missing_counts"), dict):
            present = {c: n for c, n in data["missing_counts"].items() if n}
            lines.append("missing: " + (", ".join(f"{c}={n}" for c, n in present.items()) if present else "none"))
        if "n_duplicate_rows" in data:
            if data.get("scoped_to"):
                lines.append(
                    f"rows repeating an earlier row on columns {data['scoped_to']} only "
                    f"(NOT whole-row duplicates): {data['n_duplicate_rows']}"
                )
            else:
                lines.append(f"exact duplicate rows: {data['n_duplicate_rows']}")
        issues = data.get("quality_issues")
        if issues is not None:
            lines.append("quality issues: " + ("none" if not issues else ""))
            lines.extend(f"  - [{i['kind']}] {i['column'] or 'dataset'}: {i['detail']}" for i in issues)
        if isinstance(data.get("describe"), dict) and data["describe"]:
            lines.append("numeric columns (mean / std / min / max):")
            for column, stats_ in list(data["describe"].items())[:12]:
                parts = [format_number(stats_.get(k)) for k in ("mean", "std", "min", "max")]
                lines.append(f"  {column}: " + " / ".join(parts))
        return truncate("\n".join(lines), max_chars)


def _quality_issues(df: pd.DataFrame, scoped_to: list[str] | None = None) -> list[dict[str, Any]]:
    """Report (not fix) basic data-quality issues, most structural first.
    ``scoped_to`` is the column subset the caller restricted the inspection
    to: duplicates are then only duplicates *on those columns*, and are
    reported as such so they cannot be mistaken for whole-row duplicates."""
    issues: list[dict[str, Any]] = []
    n_rows = len(df)

    for column in df.columns:
        n_missing = int(df[column].isna().sum())
        if n_missing:
            issues.append(
                {
                    "kind": "missing_values",
                    "column": column,
                    "count": n_missing,
                    "detail": f"{n_missing} of {n_rows} values are blank ({100 * n_missing / n_rows:.1f}%)",
                }
            )

    n_duplicates = int(df.duplicated().sum())
    if n_duplicates and scoped_to:
        issues.append(
            {
                "kind": "duplicates_in_columns",
                "column": ", ".join(scoped_to),
                "count": n_duplicates,
                "detail": (
                    f"{n_duplicates} rows repeat an earlier row when only columns {scoped_to} are compared "
                    "(NOT whole-row duplicates; inspect all columns to count those)"
                ),
            }
        )
    elif n_duplicates:
        issues.append(
            {
                "kind": "duplicates",
                "column": None,
                "count": n_duplicates,
                "detail": f"{n_duplicates} rows are exact duplicates of an earlier row",
            }
        )

    for column in df.columns:
        numeric = _numeric_values(df[column], column, issues)
        if numeric is None or len(numeric) < _MIN_VALUES_FOR_OUTLIERS:
            continue
        issues.extend(_outlier_and_sign_issues(column, numeric))
    return issues


def _numeric_values(series: pd.Series, column: str, issues: list[dict[str, Any]]) -> pd.Series | None:
    """Numeric values of a column, or ``None`` if it is not numeric. A text
    column that is mostly numbers with a few junk entries is reported as an
    issue and its parsable part is returned."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return None
    if pd.api.types.is_numeric_dtype(series):
        return series.dropna().astype(float)

    present = series.dropna()
    present = present[present.astype(str).str.strip() != ""]
    if present.empty:
        return None
    parsed = pd.to_numeric(present, errors="coerce")
    parsable = parsed.notna()
    if parsable.mean() < _NUMERIC_TEXT_FRACTION:
        return None
    if not parsable.all():
        bad = present[~parsable]
        examples = ", ".join(repr(v) for v in bad.astype(str).unique()[:_MAX_EXAMPLES])
        issues.append(
            {
                "kind": "non_numeric_text",
                "column": column,
                "count": int(len(bad)),
                "detail": (
                    f"column is stored as text; {int(parsable.sum())} of {len(present)} non-blank entries are "
                    f"numbers and {len(bad)} are not (e.g. {examples})"
                ),
            }
        )
    return parsed[parsable].astype(float)


def _outlier_and_sign_issues(column: str, values: pd.Series) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        low, high = q1 - _OUTLIER_IQR_MULTIPLIER * iqr, q3 + _OUTLIER_IQR_MULTIPLIER * iqr
        outside = values[(values < low) | (values > high)]
        if len(outside):
            issues.append(
                {
                    "kind": "outliers",
                    "column": column,
                    "count": int(len(outside)),
                    "detail": (
                        f"{len(outside)} values lie outside [{format_number(float(low))}, {format_number(float(high))}] "
                        f"({_OUTLIER_IQR_MULTIPLIER:g}xIQR fences); most extreme: {format_number(float(outside.abs().max()))}"
                    ),
                }
            )
    negatives = values[values < 0]
    if len(negatives):
        issues.append(
            {
                "kind": "negative_values",
                "column": column,
                "count": int(len(negatives)),
                "detail": f"{len(negatives)} negative values (minimum {format_number(float(negatives.min()))})",
            }
        )
    return issues


def _clean_json(obj: Any) -> Any:
    """Replace NaN/Inf and numpy scalars with JSON-safe Python values."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj
