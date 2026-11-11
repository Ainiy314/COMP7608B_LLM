"""Statistical Analysis Tool (CLAUDE.md section 4.3).

Semantic responsibility: statistical tests, correlation, hypothesis
testing, confidence intervals. Exposes a small set of named tests rather
than individual scipy functions, so the LLM chooses "run a statistical
test" and then a test *kind* -- still a semantic-level decision.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import stats

from tools.base import Tool, ToolResult, ToolStatus, format_number, truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState

_TESTS = {"ttest_ind", "pearsonr", "chi2_contingency", "describe_ci"}

PREMISES_SCHEMA_VERSION = 1
"""Version of the ``premises`` block every successful result carries
(RELIABILITY.md 7.2). The block describes the computation -- how many rows
were used, whether a test's premises held -- and is not a result: no check
draws a conclusion from it, and its numbers are not sources for an answer."""


class StatisticalAnalysisTool(Tool):
    name = "statistical_analysis"
    description = (
        "Run a statistical test or compute confidence intervals: two-sample "
        "t-test (ttest_ind), Pearson correlation (pearsonr), chi-square test "
        "of independence (chi2_contingency), or a mean with a confidence "
        "interval (describe_ci). Use this for hypothesis testing or "
        "quantifying uncertainty, not for plain aggregation. "
        "For ttest_ind, either pass two numeric columns to compare directly "
        "(columns=[numeric_a, numeric_b]), or compare one numeric column "
        "across two groups of a categorical column via "
        "columns=[numeric_col], group_by=<categorical column>, and "
        "optionally groups=[group_a, group_b] if that column has more than "
        "two distinct values."
    )
    capabilities = ["hypothesis_testing", "correlation_analysis", "confidence_intervals"]
    required_arguments = ["test", "columns"]
    output_description = "Test statistic, p-value, and related quantities for the requested statistical test."
    estimated_cost = 0.3
    expected_reliability = 0.95

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "test": {"type": "string", "enum": sorted(_TESTS)},
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Columns the test needs: 2 numeric columns for ttest_ind/pearsonr "
                    "(or 1 numeric column for ttest_ind if 'group_by' is given), "
                    "2 categorical columns for chi2_contingency, 1 numeric column for describe_ci."
                ),
            },
            "group_by": {
                "type": "string",
                "required": False,
                "description": (
                    "ttest_ind only: a categorical column whose two groups the single "
                    "numeric 'columns' entry is compared across, instead of comparing "
                    "two numeric columns directly."
                ),
            },
            "groups": {
                "type": "array",
                "items": {"type": "string"},
                "required": False,
                "description": (
                    "ttest_ind + group_by only: exactly 2 values of 'group_by' to compare, "
                    "if that column has more than 2 distinct values."
                ),
            },
            "confidence": {
                "type": "number",
                "default": 0.95,
                "description": "Confidence level for describe_ci.",
            },
        }

    def run(
        self,
        state: "AnalysisState",
        test: str = "",
        columns: list[str] | None = None,
        group_by: str | None = None,
        groups: list[str] | None = None,
        confidence: float = 0.95,
        **_: Any,
    ) -> ToolResult:
        if test not in _TESTS:
            return self._error(f"unknown test {test!r}, expected one of {sorted(_TESTS)}")
        columns = columns or []
        df = state.dataframe
        missing_cols = [c for c in columns if c not in df.columns]
        if missing_cols:
            return self._error(f"unknown columns: {missing_cols}")
        if group_by and group_by not in df.columns:
            return self._error(f"unknown column: {group_by}")

        try:
            if test == "ttest_ind":
                if group_by:
                    if len(columns) != 1:
                        return self._error("ttest_ind with group_by requires exactly 1 numeric column")
                    value_col = columns[0]
                    sub = df[[value_col, group_by]].dropna()
                    distinct = sub[group_by].unique().tolist()
                    if groups:
                        if len(groups) != 2:
                            return self._error("'groups' must contain exactly 2 values")
                        # Match by text as well, so "1" finds the integer 1: the
                        # model writes group labels as strings whatever the dtype.
                        by_text = {str(v).strip(): v for v in distinct}
                        matched = [g if g in distinct else by_text.get(str(g).strip()) for g in groups]
                        missing_groups = [g for g, m in zip(groups, matched) if m is None]
                        if missing_groups:
                            return self._error(f"group(s) not found in {group_by!r}: {missing_groups}")
                        group_a, group_b = matched
                    else:
                        if len(distinct) != 2:
                            return self._error(
                                f"{group_by!r} has {len(distinct)} distinct values {distinct}; "
                                "pass 'groups' with the 2 values to compare"
                            )
                        group_a, group_b = distinct
                    a = sub.loc[sub[group_by] == group_a, value_col].to_numpy(dtype=float)
                    b = sub.loc[sub[group_by] == group_b, value_col].to_numpy(dtype=float)
                    label_a, label_b = str(group_a), str(group_b)
                    rows = _rows(
                        len(df),
                        len(a) + len(b),
                        [
                            _missing(df, [value_col, group_by], len(df) - len(sub)),
                            {"reason": "other_group", "columns": [group_by], "n": len(sub) - len(a) - len(b)},
                        ],
                    )
                else:
                    if len(columns) != 2:
                        return self._error(
                            "ttest_ind requires exactly 2 numeric columns, or 1 numeric column plus 'group_by'"
                        )
                    a = df[columns[0]].dropna().to_numpy(dtype=float)
                    b = df[columns[1]].dropna().to_numpy(dtype=float)
                    label_a, label_b = columns[0], columns[1]
                    # Each column drops its own missing values, so a row is
                    # used when it contributes a value to either sample.
                    n_any = int(df[columns].notna().any(axis=1).sum())
                    rows = _rows(len(df), n_any, [_missing(df, columns, len(df) - n_any, how="all")])
                    rows["values_used"] = {columns[0]: int(len(a)), columns[1]: int(len(b))}

                res = stats.ttest_ind(a, b, equal_var=False)
                data = {
                    "statistic": float(res.statistic),
                    "p_value": float(res.pvalue),
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                }
                diagnostics: list[dict[str, Any]] = []
                summary = f"Welch t-test {label_a} vs {label_b}: t={data['statistic']:.4f}, p={data['p_value']:.4g}"

            elif test == "pearsonr":
                if len(columns) != 2:
                    return self._error("pearsonr requires exactly 2 numeric columns")
                sub = df[columns].dropna()
                r, p = stats.pearsonr(sub[columns[0]].to_numpy(dtype=float), sub[columns[1]].to_numpy(dtype=float))
                data = {"r": float(r), "p_value": float(p), "n": int(len(sub))}
                rows = _rows(len(df), len(sub), [_missing(df, columns, len(df) - len(sub))])
                diagnostics = [
                    {
                        "name": "pearson_sample_size",
                        "rule": "n_used >= 3 (two points always lie on a line, so with n_used = 2 r is +1 or -1 whatever the data)",
                        "observed": {"n_used": int(len(sub))},
                        "met": len(sub) >= 3,
                        "meaning": "with fewer than 3 complete pairs r can be computed but says nothing about the relationship",
                    }
                ]
                summary = f"Pearson r({columns[0]}, {columns[1]}) = {r:.4f}, p={p:.4g}, n={len(sub)}"

            elif test == "chi2_contingency":
                if len(columns) != 2:
                    return self._error("chi2_contingency requires exactly 2 categorical columns")
                table = pd.crosstab(df[columns[0]], df[columns[1]])
                chi2, p, dof, expected = stats.chi2_contingency(table)
                data = {
                    "chi2": float(chi2),
                    "p_value": float(p),
                    "dof": int(dof),
                    "table": _clean(table.to_dict()),
                }
                n_used = int(table.to_numpy().sum())
                rows = _rows(len(df), n_used, [_missing(df, columns, len(df) - n_used)])
                diagnostics = [_expected_frequencies(np.asarray(expected, dtype=float), int(dof))]
                summary = f"Chi-square({columns[0]}, {columns[1]}): chi2={chi2:.4f}, p={p:.4g}, dof={dof}"

            else:  # describe_ci
                if len(columns) != 1:
                    return self._error("describe_ci requires exactly 1 numeric column")
                values = df[columns[0]].dropna().to_numpy(dtype=float)
                if len(values) < 2:
                    return self._error("need at least 2 non-missing values for a confidence interval")
                mean = float(np.mean(values))
                sem = stats.sem(values)
                interval = stats.t.interval(confidence, len(values) - 1, loc=mean, scale=sem)
                data = {
                    "mean": mean,
                    "std": float(np.std(values, ddof=1)),
                    "n": int(len(values)),
                    "confidence": confidence,
                    "ci_low": float(interval[0]),
                    "ci_high": float(interval[1]),
                }
                rows = _rows(len(df), len(values), [_missing(df, columns, len(df) - len(values))])
                diagnostics = []
                summary = (
                    f"mean({columns[0]})={mean:.4f}, {int(confidence * 100)}% CI="
                    f"[{data['ci_low']:.4f}, {data['ci_high']:.4f}], n={len(values)}"
                )

            data["premises"] = _clean(
                {"schema_version": PREMISES_SCHEMA_VERSION, "test": test, "rows": rows, "diagnostics": diagnostics}
            )
            return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)
        except Exception as exc:  # noqa: BLE001 - tool boundary
            return self._error(str(exc))

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        """Every scalar statistic (statistic, p_value, r, ci bounds, n, ...);
        a contingency table is reduced to its shape, and the premises block
        to one sentence about the rows used and any premise that did not hold."""
        parts = []
        for key, value in data.items():
            if key == "table" and isinstance(value, dict):
                parts.append(f"table={len(value)}x{len(next(iter(value.values()), {}))} contingency")
            elif isinstance(value, (int, float, str)):
                parts.append(f"{key}={format_number(value)}")
        text = ", ".join(parts)
        note = _premises_note(data.get("premises"))
        return truncate(f"{text}. {note}" if note else text, max_chars)


def _rows(n_input: int, n_used: int, excluded: list[dict[str, Any]]) -> dict[str, Any]:
    """Row counts of one computation: a fact, with no "met / not met"."""
    excluded = [entry for entry in excluded if entry["n"] > 0]
    return {
        "n_input": int(n_input),
        "n_used": int(n_used),
        "n_excluded": int(n_input) - int(n_used),
        "excluded": excluded,
    }


def _missing(df: pd.DataFrame, columns: list[str], n: int, how: str = "any") -> dict[str, Any]:
    """Rows left out because of missing values in ``columns`` (``how="any"``:
    missing in at least one of them; ``"all"``: missing in every one)."""
    return {
        "reason": "missing_value",
        "columns": list(columns),
        "how": how,
        "n": int(n),
        "missing_by_column": {c: int(df[c].isna().sum()) for c in columns},
    }


def _expected_frequencies(expected: np.ndarray, dof: int) -> dict[str, Any]:
    """Cochran's (1954) rule of thumb for the chi-square approximation: no
    expected count below 1 and at most 20% of the cells below 5. For a 2x2
    table that means every expected count is at least 5."""
    n_cells = int(expected.size)
    below_5 = int((expected < 5).sum())
    below_1 = int((expected < 1).sum())
    share = below_5 / n_cells if n_cells else 0.0
    return {
        "name": "chi2_expected_frequencies",
        "rule": "no expected count < 1 and at most 20% of cells with expected count < 5 (Cochran 1954)",
        "observed": {
            "n_rows": int(expected.shape[0]) if expected.ndim == 2 else 0,
            "n_columns": int(expected.shape[1]) if expected.ndim == 2 else 0,
            "min_expected": float(expected.min()) if n_cells else None,
            "n_cells_below_5": below_5,
            "share_cells_below_5": share,
            "n_cells_below_1": below_1,
            "continuity_correction": dof == 1,  # scipy applies Yates' correction when dof is 1
        },
        "met": below_1 == 0 and share <= 0.2,
        "meaning": "the chi-square approximation may be inaccurate, so the p-value is less trustworthy",
    }


def _premises_note(premises: Any) -> str:
    """One sentence for the model; empty for a result recorded without premises."""
    if not isinstance(premises, dict):
        return ""
    rows = premises.get("rows") or {}
    notes = []
    if rows.get("n_excluded"):
        reasons = ", ".join(f"{e['n']} {e['reason']}" for e in rows.get("excluded", []))
        notes.append(f"Rows used: {rows.get('n_used')} of {rows.get('n_input')} ({reasons})")
    for diagnostic in premises.get("diagnostics") or []:
        if diagnostic.get("met") is False:
            notes.append(f"Premise not met ({diagnostic['name']}): {diagnostic['meaning']}")
    return "; ".join(notes)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(obj, np.integer):
        return int(obj)
    return obj
