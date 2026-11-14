"""Python Analysis Tool (CLAUDE.md section 4.2).

Semantic responsibility: general tabular computation -- filtering,
grouping, aggregation, transformation, arbitrary numerical calculations.
Rather than exposing "groupby", "merge", "mean", etc. as separate LLM
tools (explicitly disallowed by section 5), this tool accepts a short
pandas/numpy code snippet and executes it against the current dataframe,
capturing whatever value the snippet assigns to ``result``.
"""

from __future__ import annotations

import io
import contextlib
import importlib
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from tools.base import Tool, ToolResult, ToolStatus, format_number, truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState

# Deliberately small and explicit: this tool runs LLM-authored snippets
# against a trusted, locally-loaded dataframe (no network, no filesystem,
# no os/sys access), not arbitrary untrusted code from the public internet.

# Modules the snippet is allowed to `import`, beyond the pd/np/scipy/stats
# already bound as locals below. Anything not in this list (os, sys,
# subprocess, socket, ...) stays blocked.
_ALLOWED_IMPORT_MODULES = {"numpy", "pandas", "scipy", "scipy.stats", "math", "statistics", "itertools", "collections", "re"}


def _restricted_import(name: str, *args: Any, **kwargs: Any) -> Any:
    # Submodules of an allowed package are allowed too: numpy and pandas import
    # their own internals (numpy._core._dtype) lazily, through this hook.
    if name not in _ALLOWED_IMPORT_MODULES and name.split(".")[0] not in {"numpy", "pandas", "scipy"}:
        raise ImportError(f"import of {name!r} is not allowed in python_analysis; allowed: {sorted(_ALLOWED_IMPORT_MODULES)}")
    return importlib.import_module(name)


_ALLOWED_BUILTINS = {
    "len": len, "range": range, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "abs": abs, "round": round, "list": list,
    "dict": dict, "set": set, "tuple": tuple, "enumerate": enumerate,
    "zip": zip, "float": float, "int": int, "str": str, "bool": bool,
    # Printed output is captured and shown with the result; ``locals`` lets a
    # snippet test which names it has defined. Saved real runs failed on
    # these three (print 71, import re 48, locals 45) and burnt a retry each.
    "print": print, "locals": locals,
    "__import__": _restricted_import,
}


def _same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same labels, dtypes and values (missing values in the same places count as equal)."""
    if a is b:
        return True
    try:
        return a.shape == b.shape and list(a.columns) == list(b.columns) and bool(a.equals(b))
    except Exception:  # noqa: BLE001 - an uncomparable frame is treated as changed
        return False


class PythonAnalysisTool(Tool):
    name = "python_analysis"
    description = (
        "Run a short pandas/numpy computation against the dataset: filtering, "
        "grouping, aggregation, transformation, or other tabular/numerical "
        "calculations that data inspection alone cannot answer. Provide a "
        "'code' snippet that assigns its answer to a variable named 'result'. "
        "'df', 'pd', 'np', 'scipy', and 'stats' (scipy.stats) are already "
        "available -- no need to import them. To clean the data for the steps "
        "that follow, assign the cleaned frame back to 'df' (e.g. df = df.dropna()): "
        "every later tool will then use it. A small set of safe modules "
        "(math, statistics, itertools, collections, re) may also be imported if "
        "needed; other imports (os, sys, subprocess, ...) are blocked."
    )
    capabilities = ["filtering", "grouping", "aggregation", "transformation", "numerical_computation"]
    required_arguments = ["code"]
    output_description = "Result of an arbitrary pandas/numpy computation (scalar, series, or dataframe)."
    estimated_cost = 0.35
    expected_reliability = 0.85

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "code": {
                "type": "string",
                "description": (
                    "Python snippet using 'df' (the dataset), 'pd', and 'np'. "
                    "Must assign the answer to a variable named 'result'. "
                    "Example: \"result = df.groupby('city')['sales'].mean()\""
                ),
            },
            "keep_duplicates": {
                "type": "boolean",
                "description": (
                    "Optional. Set to true when exact duplicate rows are counted on purpose; "
                    "the choice is recorded with the step."
                ),
            },
        }

    def run(self, state: "AnalysisState", code: str = "", **_: Any) -> ToolResult:
        if not code or not code.strip():
            return self._error("no code provided")

        # The snippet works on its own copy, so the shared working dataset only
        # changes through the result returned below, never as a side effect.
        original = state.dataframe
        df = original.copy()
        before_shape = (len(original), list(original.columns))
        local_ns: dict[str, Any] = {"df": df, "pd": pd, "np": np, "scipy": scipy, "stats": stats}
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                exec(  # noqa: S102 - intentional, sandboxed namespace; see module docstring
                    compile(code, "<python_analysis_tool>", "exec"),
                    {"__builtins__": _ALLOWED_BUILTINS},
                    local_ns,
                )
        except Exception as exc:  # noqa: BLE001 - tool boundary
            return self._error(f"{type(exc).__name__}: {exc}")

        if "result" not in local_ns:
            return self._error("code did not assign a 'result' variable")

        result = local_ns["result"]
        data = _serialize_result(result)
        if result is None:
            data["no_result"] = True  # the snippet assigned None (a NaN result is serialized as None too)
        printed = stdout.getvalue().strip()
        summary = f"Executed code; {self.describe_result(data, _SUMMARY_PREVIEW_CHARS)}"
        if printed:
            summary += f" stdout: {printed[:200]}"
        data["code"] = code
        if printed:
            data["stdout"] = printed

        # Whatever `df` holds after the snippet becomes the shared working
        # dataset if its contents differ from the frame the snippet received:
        # a reassignment (`df = df.dropna()`) or an in-place edit
        # (`df['x'] = df['x'].fillna(0)`), including one that keeps the shape.
        after = local_ns.get("df")
        replaced = None
        if isinstance(after, pd.DataFrame) and not _same_frame(after, original):
            replaced = after
        edited_in_place = replaced is not None and replaced is df
        if replaced is not None and (len(replaced), list(replaced.columns)) == before_shape:
            summary += " Working dataset changed (values or types, same shape); all later steps use it."
        elif replaced is not None:
            summary += (
                f" Working dataset replaced: {before_shape[0]} -> {len(replaced)} rows, "
                f"{len(replaced.columns)} columns; all later steps use it."
            )

        return ToolResult(
            tool_name=self.name,
            status=ToolStatus.SUCCESS,
            summary=summary,
            data=data,
            dataframe=replaced,
            dataframe_edited_in_place=edited_in_place,
        )

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        """Scalars in full; series/dicts/lists as their first entries; a
        dataframe as shape + columns + a few rows -- never the whole thing."""
        kind, value = data.get("kind"), data.get("value")
        if kind == "dataframe":
            columns = list(value) if isinstance(value, dict) else []
            n_rows = (data.get("shape") or [0])[0]
            rows = [
                {c: value[c][i] for c in columns[:12]} for i in range(min(_PREVIEW_ROWS, n_rows))
            ] if columns else []
            text = f"dataframe {n_rows} rows x {len(columns)} columns; columns={columns[:20]}; first rows: {rows}"
            if n_rows > _PREVIEW_ROWS:
                text += f" ... ({n_rows - _PREVIEW_ROWS} more rows not shown)"
        elif kind in ("series", "dict") and isinstance(value, dict):
            shown = ", ".join(f"{k}: {_fmt(v)}" for k, v in list(value.items())[:_PREVIEW_ENTRIES])
            more = f" ... ({len(value) - _PREVIEW_ENTRIES} more entries)" if len(value) > _PREVIEW_ENTRIES else ""
            text = f"{kind} with {len(value)} entries: {{{shown}}}{more}"
        elif kind in ("list", "tuple") and isinstance(value, list):
            shown = ", ".join(_fmt(v) for v in value[:_PREVIEW_ENTRIES])
            more = f" ... ({len(value) - _PREVIEW_ENTRIES} more items)" if len(value) > _PREVIEW_ENTRIES else ""
            text = f"{kind} of {len(value)} items: [{shown}]{more}"
        else:
            text = f"{kind} = {_fmt(value)}"
        if data.get("stdout"):
            text += f"\nstdout: {data['stdout']}"
        return truncate(text, max_chars)


_PREVIEW_ROWS = 5
_PREVIEW_ENTRIES = 20
_SUMMARY_PREVIEW_CHARS = 140  # the one-line summary carries a short preview of the result


def _fmt(value: Any) -> str:
    return format_number(value) if isinstance(value, (int, float)) else str(value)


def _serialize_result(result: Any) -> dict[str, Any]:
    if isinstance(result, pd.DataFrame):
        return {"kind": "dataframe", "value": _clean(result.to_dict(orient="list")), "shape": list(result.shape)}
    if isinstance(result, pd.Series):
        return {"kind": "series", "value": _clean(result.to_dict())}
    if isinstance(result, (np.generic,)):
        return {"kind": "scalar", "value": _clean(result.item())}
    if isinstance(result, (int, float, str, bool)) or result is None:
        return {"kind": "scalar", "value": _clean(result)}
    if isinstance(result, (list, tuple, dict)):
        return {"kind": type(result).__name__, "value": _clean(result)}
    return {"kind": type(result).__name__, "value": str(result)}


def _clean(obj: Any) -> Any:
    # Results may contain tables inside mappings/lists, not just at the root.
    # Keep the same structured representation as a top-level table.
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return _serialize_result(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
