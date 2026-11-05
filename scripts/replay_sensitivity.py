"""Offline replay for RELIABILITY.md section 12 (no LLM calls, no tokens).

For every saved real run in ``outputs/runs/`` this script re-executes the
run's recorded tool calls -- first on the data as given, then on each
"alternative treatment" of the data -- and reports whether the number the
final answer states would change.

    python scripts/replay_sensitivity.py                  # table + totals
    python scripts/replay_sensitivity.py --json out.json  # also write every row

How a run is replayed
---------------------
* Start from the raw dataset (or a variant of it) and run the recorded
  ``python_analysis`` / ``sql_analysis`` / ``statistical_analysis`` calls in
  order with the real tools, so cleaning steps are replayed too.
* The *source step* of the answer is the latest successful analysis step whose
  output contains a number the answer states; a step that is a cross-check of
  another (``check_of``) is used only if nothing else matches.
* A variant "changes the answer" when a value at the same place in the source
  step's output differs by more than ``REL_TOL``.

Variants are derived from what ``data_inspection`` reports on the raw data,
plus ``one_row_per:<column>`` for the hand-named identifier column below
(RELIABILITY.md section 5.1, still undecided).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Callable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent.numbers import extract_numbers, is_supported  # noqa: E402
from tools.base import ToolStatus  # noqa: E402
from tools.registry import ToolRegistry, default_tools  # noqa: E402

RUNS_DIR = REPO_ROOT / "outputs" / "runs"
DATASET = REPO_ROOT / "data" / "dirty_sales.csv"
ANALYSIS_TOOLS = ("python_analysis", "sql_analysis", "statistical_analysis")
IDENTIFIER_COLUMN = "order_id"
REL_TOL = 1e-6
_SKIP_KEYS = {"code", "query", "stdout", "check_of", "shape", "kind", "columns", "truncated", "premises"}

Variant = Callable[[pd.DataFrame], pd.DataFrame]


def build_variants(raw: pd.DataFrame, registry: ToolRegistry) -> dict[str, Variant]:
    holder = types.SimpleNamespace(dataframe=raw.copy())
    issues = registry.get("data_inspection").run(holder, aspect="quality").data["quality_issues"]
    variants: dict[str, Variant] = {}
    for issue in issues:
        kind, column = issue["kind"], issue["column"]
        if kind == "duplicates":
            variants["dedup_rows"] = lambda df: df.drop_duplicates()
        elif kind == "missing_values":
            variants[f"drop_null:{column}"] = lambda df, c=column: df[df[c].notna()]
        elif kind == "non_numeric_text":
            variants[f"drop_non_numeric:{column}"] = lambda df, c=column: df[
                df[c].isna() | pd.to_numeric(df[c], errors="coerce").notna()
            ]
        elif kind == "outliers":
            variants[f"drop_outliers:{column}"] = lambda df, c=column: df[~_outside_fences(df[c])]
        elif kind == "negative_values":
            variants[f"drop_negative:{column}"] = lambda df, c=column: df[
                ~(pd.to_numeric(df[c], errors="coerce") < 0)
            ]
    variants[f"one_row_per:{IDENTIFIER_COLUMN}"] = lambda df: df.drop_duplicates(subset=[IDENTIFIER_COLUMN])
    return variants


def _outside_fences(column: pd.Series) -> pd.Series:
    values = pd.to_numeric(column, errors="coerce")
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = 3 * (q3 - q1)
    return (values < q1 - spread) | (values > q3 + spread)


def replay(observations: list[dict[str, Any]], frame: pd.DataFrame, registry: ToolRegistry) -> dict[int, dict | None]:
    """Recorded analysis calls re-run in order; ``None`` for a call that fails."""
    holder = types.SimpleNamespace(dataframe=frame.copy().reset_index(drop=True))
    results: dict[int, dict | None] = {}
    for obs in observations:
        if obs["tool_name"] not in ANALYSIS_TOOLS:
            continue
        result = registry.get(obs["tool_name"]).run(holder, **obs["tool_input"])
        if result.status is ToolStatus.SUCCESS:
            results[obs["step"]] = result.data
            if result.dataframe is not None:
                holder.dataframe = result.dataframe
        else:
            results[obs["step"]] = None
    return results


def flatten(data: Any, prefix: str = "") -> dict[str, float]:
    """Every number in a tool output, addressed by where it sits."""
    out: dict[str, float] = {}
    if isinstance(data, bool) or data is None:
        return out
    if isinstance(data, (int, float)):
        out[prefix or "value"] = float(data)
    elif isinstance(data, dict):
        columns = data.get("columns") if data.get("kind") == "rows" else None
        for key, value in data.items():
            if key in _SKIP_KEYS:
                continue
            if columns and key == "value":
                for i, row in enumerate(value):
                    label = row[0] if row and isinstance(row[0], str) else i
                    for name, cell in zip(columns, row):
                        out.update(flatten(cell, f"{label}/{name}"))
            else:
                out.update(flatten(value, f"{prefix}/{key}" if prefix else str(key)))
    elif isinstance(data, list):
        for i, value in enumerate(data):
            out.update(flatten(value, f"{prefix}/{i}"))
    return out


def source_step(observations: list[dict[str, Any]], answer: str) -> tuple[int | None, list[str]]:
    """(step, paths of the answer's numbers in that step's output)."""
    mentions = extract_numbers(answer)
    fallback: tuple[int | None, list[str]] = (None, [])
    for obs in reversed(observations):
        if obs["tool_name"] not in ANALYSIS_TOOLS or obs["status"] != "success":
            continue
        values = flatten(obs["data"])
        paths = [p for p, v in values.items() if any(is_supported(m, [v]) for m in mentions)]
        if not paths:
            continue
        if "check_of" not in obs["data"]:
            return obs["step"], paths
        if fallback[0] is None:
            fallback = (obs["step"], paths)
    return fallback


def compare(base: dict | None, variant: dict | None, paths: list[str]) -> tuple[str, float]:
    """('same' | 'changed' | 'failed' | 'restructured', largest relative change)."""
    if base is None:
        return "failed", 0.0
    if variant is None:
        return "failed", 0.0
    before, after = flatten(base), flatten(variant)
    largest, missing = 0.0, False
    for path in paths:
        if path not in before:
            continue
        if path not in after:
            missing = True
            continue
        scale = max(abs(before[path]), 1e-12)
        largest = max(largest, abs(after[path] - before[path]) / scale)
    if largest > REL_TOL:
        return "changed", largest
    return ("restructured" if missing else "same"), largest


def columns_named(text: str, columns: list[str]) -> list[str]:
    return [c for c in columns if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", text)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", help="write every (run, variant) row to this file")
    args = parser.parse_args()

    registry = ToolRegistry(default_tools())
    raw = pd.read_csv(DATASET)
    variants = build_variants(raw, registry)
    issue_columns = sorted({name.split(":", 1)[1] for name in variants if ":" in name and not name.startswith("one_row")})

    rows: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        summary, response = saved["summary"], saved["response"]
        observations = response["observations"]
        answer = (response.get("answer") or {}).get("text") or ""
        step, paths = source_step(observations, answer)
        run = {
            "task_id": summary.get("task_id"),
            "correct": summary.get("final_answer_correct"),
            "source_step": step,
            "source_tool": None,
            "reproduced": None,
            "columns_named": [],
            "issue_columns_named": [],
        }
        runs.append(run)
        if step is None:
            continue
        source = next(o for o in observations if o["step"] == step)
        text = str(source["tool_input"].get("code") or source["tool_input"].get("query") or json.dumps(source["tool_input"]))
        run["source_tool"] = source["tool_name"]
        run["columns_named"] = columns_named(text, [str(c) for c in raw.columns])
        run["issue_columns_named"] = [c for c in run["columns_named"] if c in issue_columns]

        base = replay(observations, raw, registry).get(step)
        run["reproduced"] = base is not None and compare(source["data"], base, paths)[0] == "same"
        for name, variant in variants.items():
            outcome, change = compare(base, replay(observations, variant(raw), registry).get(step), paths)
            rows.append({"task_id": run["task_id"], "correct": run["correct"], "variant": name,
                         "outcome": outcome, "relative_change": change})

    names = list(variants)
    print("Variants:", ", ".join(names))
    print(f"\n{'task':5} {'ok':3} {'src':4} {'tool':21} {'repro':5}  changed under (relative change)")
    for run in runs:
        changed = [f"{r['variant']} ({r['relative_change']:.3g})" for r in rows
                   if r["task_id"] == run["task_id"] and r["outcome"] == "changed"]
        other = [f"{r['variant']}={r['outcome']}" for r in rows
                 if r["task_id"] == run["task_id"] and r["outcome"] in ("failed", "restructured")]
        print(f"{run['task_id'] or '?':5} {'Y' if run['correct'] else 'N':3} {str(run['source_step']):4} "
              f"{str(run['source_tool']):21} {str(run['reproduced']):5}  {'; '.join(changed) or '-'}"
              + (f"   [{'; '.join(other)}]" if other else ""))

    print(f"\n{'variant':30} changed/correct  changed/wrong  failed  restructured")
    for name in names:
        sel = [r for r in rows if r["variant"] == name]
        right = [r for r in sel if r["correct"]]
        wrong = [r for r in sel if r["correct"] is False]
        print(f"{name:30} {sum(r['outcome'] == 'changed' for r in right):>3}/{len(right):<10} "
              f"{sum(r['outcome'] == 'changed' for r in wrong):>3}/{len(wrong):<9} "
              f"{sum(r['outcome'] == 'failed' for r in sel):>6}  {sum(r['outcome'] == 'restructured' for r in sel):>6}")

    changes = sorted(r["relative_change"] for r in rows if r["outcome"] == "changed")
    if changes:
        bands = [(0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, float("inf"))]
        print("\nSize of the changes (relative):",
              ", ".join(f"{lo:g}-{hi:g}: {sum(lo < c <= hi for c in changes)}" for lo, hi in bands))

    with_source = [r for r in runs if r["source_step"] is not None]
    print(f"\nRuns with a source step: {len(with_source)}/{len(runs)}; reproduced exactly on replay: "
          f"{sum(bool(r['reproduced']) for r in with_source)}")
    print(f"Source step names at least one dataset column: {sum(bool(r['columns_named']) for r in with_source)}"
          f"/{len(with_source)}; names a column that has a data-quality finding: "
          f"{sum(bool(r['issue_columns_named']) for r in with_source)}/{len(with_source)}")

    if args.json:
        Path(args.json).write_text(json.dumps({"runs": runs, "rows": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
