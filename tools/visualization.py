"""Visualization Tool (CLAUDE.md section 4.4).

Semantic responsibility: generate a plot that supports analytical
reasoning (inspect a distribution, compare groups, show a trend) -- not
"call matplotlib.bar" / "call matplotlib.plot" as separate tools.
Saves a PNG artifact and also returns the underlying numeric summary the
plot is built from, so verification can check the plot's data without
touching image pixels.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # headless: no display needed to run/test this tool
import matplotlib.pyplot as plt
import numpy as np

from tools.base import Tool, ToolResult, ToolStatus, format_number, truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState

_KINDS = {"histogram", "bar", "scatter", "line", "box"}


def grouped_columns(x: str | None, y: str | None, group_by: str | None) -> tuple[str | None, str | None]:
    """(value column, group column) of a bar or box plot.

    Two ways of asking are accepted. With ``y`` it is read as a plot is
    described: groups on x, values on y (``group_by``, if also given, names the
    groups). Without ``y`` the value column is ``x`` and the groups are
    ``group_by``. The trial run showed the model asking the first way."""
    if y:
        return y, group_by or x
    return x, group_by

# Repo-root-relative, independent of the process's current working
# directory (matters once this runs under a FastAPI/uvicorn server that
# may be started from backend/ instead of the repo root).
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = str(REPO_ROOT / "outputs" / "plots")


class VisualizationTool(Tool):
    name = "visualization"
    description = (
        "Create a plot to support analytical reasoning: a histogram to inspect "
        "a distribution, a bar chart to compare groups, a scatter plot for the "
        "relationship between two numeric columns, a line plot for a trend, or "
        "a box plot to compare distributions across groups."
    )
    capabilities = ["distribution_inspection", "group_comparison", "trend_analysis"]
    required_arguments = ["kind", "x"]
    output_description = "A saved plot image (PNG path) plus the numeric data it was built from."
    estimated_cost = 0.4
    expected_reliability = 0.9

    def __init__(self, output_dir: str = DEFAULT_OUTPUT_DIR) -> None:
        self.output_dir = output_dir

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "kind": {"type": "string", "enum": sorted(_KINDS)},
            "x": {"type": "string", "description": "Column on the x-axis (bar/box: the groups when y is given)."},
            "y": {"type": "string", "required": False, "description": "Column on the y-axis (scatter/line; bar/box: the numeric values, mean per group for bar)."},
            "group_by": {"type": "string", "required": False, "description": "Grouping column (bar/box); optional when x already names the groups and y the values."},
        }

    def run(
        self,
        state: "AnalysisState",
        kind: str = "",
        x: str = "",
        y: str | None = None,
        group_by: str | None = None,
        **_: Any,
    ) -> ToolResult:
        if kind not in _KINDS:
            return self._error(f"unknown kind {kind!r}, expected one of {sorted(_KINDS)}")
        df = state.dataframe
        for col in filter(None, [x, y, group_by]):
            if col not in df.columns:
                return self._error(f"unknown column: {col}")

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            data: dict[str, Any] = {"kind": kind}

            if kind == "histogram":
                values = df[x].dropna().to_numpy(dtype=float)
                counts, edges = np.histogram(values, bins=min(20, max(5, len(values) // 5 or 1)))
                ax.hist(values, bins=edges)
                ax.set_xlabel(x)
                data.update(counts=counts.tolist(), bin_edges=edges.tolist(), n=int(len(values)))

            elif kind == "bar":
                value, group = grouped_columns(x, y, group_by)
                if not group or group == value:
                    return self._error("bar needs groups and values: x = group column and y = numeric column (or x = numeric column and group_by)")
                agg = df.groupby(group)[value].mean()
                ax.bar(agg.index.astype(str), agg.to_numpy())
                ax.set_xlabel(group)
                ax.set_ylabel(f"mean({value})")
                data.update(value_column=value, group_column=group, categories=agg.index.astype(str).tolist(), values=agg.to_numpy().tolist())

            elif kind == "scatter":
                if not y:
                    return self._error("scatter requires 'y'")
                sub = df[[x, y]].dropna()
                ax.scatter(sub[x], sub[y], alpha=0.6)
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                data.update(n=int(len(sub)))
                xs, ys = sub[x].to_numpy(dtype=float), sub[y].to_numpy(dtype=float)
                if len(sub) >= 3 and xs.std() > 0 and ys.std() > 0:
                    data["r"] = float(np.corrcoef(xs, ys)[0, 1])

            elif kind == "line":
                if not y:
                    return self._error("line requires 'y'")
                sub = df[[x, y]].dropna().sort_values(x)
                ax.plot(sub[x], sub[y])
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                data.update(n=int(len(sub)))
                if len(sub):
                    ys = sub[y].to_numpy(dtype=float)
                    data.update(y_first=float(ys[0]), y_last=float(ys[-1]), y_min=float(ys.min()), y_max=float(ys.max()))

            else:  # box
                value, group = grouped_columns(x, y, group_by)
                if group == value:
                    group = None
                if group:
                    named = [(str(k), g.dropna().to_numpy(dtype=float)) for k, g in df.groupby(group)[value]]
                else:
                    named = [(value, df[value].dropna().to_numpy(dtype=float))]
                ax.boxplot([values for _, values in named], tick_labels=[name for name, _ in named])
                if group:
                    ax.set_xlabel(group)
                ax.set_ylabel(value)
                data.update(value_column=value, group_column=group)
                data["groups"] = {name: _box_summary(values) for name, values in named}

            ax.set_title(f"{kind} of {x}" + (f" vs {y}" if y else ""))
            fig.tight_layout()

            filename = f"{kind}_{uuid.uuid4().hex[:8]}.png"
            path = os.path.join(self.output_dir, filename)
            fig.savefig(path)
            plt.close(fig)

            summary = f"Saved {kind} plot of '{x}'" + (f" vs '{y}'" if y else "") + f" as {filename}"
            return ToolResult(
                tool_name=self.name,
                status=ToolStatus.SUCCESS,
                summary=summary,
                data=data,
                artifacts=[path],
            )
        except Exception as exc:  # noqa: BLE001 - tool boundary
            plt.close("all")
            return self._error(str(exc))

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        """The numbers a plot shows (the LLM cannot look at a PNG): bin counts
        for a histogram, bar heights, box statistics with outliers, endpoints
        of a line, the correlation of a scatter."""
        kind = data.get("kind")
        parts = [f"{kind} plot"]
        if "n" in data:
            parts.append(f"n={data['n']}")
        if kind == "histogram" and data.get("counts"):
            counts, edges = data["counts"], data["bin_edges"]
            peak = max(range(len(counts)), key=counts.__getitem__)
            parts.append(
                f"{len(counts)} bins over [{format_number(edges[0])}, {format_number(edges[-1])}]; "
                f"counts={counts}; fullest bin [{format_number(edges[peak])}, {format_number(edges[peak + 1])}] has {counts[peak]}"
            )
        elif kind == "bar":
            pairs = list(zip(data.get("categories", []), data.get("values", [])))
            parts.append("mean per group: " + ", ".join(f"{c}={format_number(v)}" for c, v in pairs[:20]))
        elif kind == "box":
            for name, summary in list(data.get("groups", {}).items())[:12]:
                parts.append(
                    f"{name}: median={format_number(summary['median'])}, q1={format_number(summary['q1'])}, "
                    f"q3={format_number(summary['q3'])}, whiskers=[{format_number(summary['whisker_low'])}, "
                    f"{format_number(summary['whisker_high'])}], {summary['n_outliers']} outliers beyond whiskers "
                    f"(extremes {[format_number(v) for v in summary['outlier_extremes']]})"
                )
        elif kind == "line" and "y_first" in data:
            parts.append(
                f"y from {format_number(data['y_first'])} to {format_number(data['y_last'])} "
                f"(min {format_number(data['y_min'])}, max {format_number(data['y_max'])})"
            )
        elif kind == "scatter" and "r" in data:
            parts.append(f"pearson r={format_number(data['r'])}")
        return truncate("; ".join(parts), max_chars)


def _box_summary(values: np.ndarray) -> dict[str, Any]:
    """Tukey box-plot statistics (whiskers at 1.5 IQR, like matplotlib)."""
    if len(values) == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None, "whisker_low": None, "whisker_high": None,
                "n_outliers": 0, "outlier_extremes": []}
    q1, median, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    outliers = np.sort(values[(values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)])
    extremes = [float(v) for v in ([*outliers[:2], *outliers[-3:]] if len(outliers) > 5 else outliers)]
    return {
        "n": int(len(values)),
        "median": median,
        "q1": q1,
        "q3": q3,
        "whisker_low": float(inside.min()),
        "whisker_high": float(inside.max()),
        "n_outliers": int(len(outliers)),
        "outlier_extremes": extremes,
    }
