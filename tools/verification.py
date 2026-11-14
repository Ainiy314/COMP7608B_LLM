"""Verification as a tool the agent chooses (round 4; proposal section 3.4:
"the agent selects appropriate verification checks").

The agent decides whether to verify, what, and how; this tool only computes
the evidence. It never decides whether an answer is right, and it never
changes the working dataset. Three modes:

* ``sensitivity`` -- re-run an earlier analysis step, unchanged, on an
  alternative treatment of exactly the data that step ran on, and report both
  results. This is the "hypothesis layer" of RELIABILITY.md section 6 (A5/A6)
  as a tool: the consequence of a data-handling choice is computed, not
  asked about.
* ``range_check`` -- count the values of a column outside a range the agent
  states (from the task or the dataset description, e.g. grades 0-20).
  Statistical inspection cannot know such a range.
* ``recompute`` -- run a second computation of the same quantity with another
  tool and compare the numbers with the earlier step (replaces the
  ``check_of`` argument of round 3).

Treatments for ``sensitivity`` (one per call):

* ``drop_duplicates`` -- remove exact duplicate rows;
* ``exclude_outliers`` + ``column`` -- remove rows whose value lies outside
  the 3xIQR fences (the rule ``data_inspection`` reports with);
* ``keep_range`` + ``column``, ``low``, ``high`` -- keep rows whose numeric
  value lies in [low, high] (blank values are kept: that is a separate choice);
* ``drop_missing`` + ``column`` -- remove rows where the column is blank;
* ``drop_non_numeric`` + ``column`` -- remove rows whose non-blank value is
  not a number.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import pandas as pd

from tools.base import Tool, ToolResult, ToolStatus, format_number

if TYPE_CHECKING:
    from agent.state import AnalysisState

MODES = ("sensitivity", "range_check", "recompute")
TREATMENTS = ("drop_duplicates", "exclude_outliers", "keep_range", "drop_missing", "drop_non_numeric")
REPLAYABLE = ("python_analysis", "sql_analysis", "statistical_analysis")
RECOMPUTE_TOOLS = ("python_analysis", "sql_analysis", "statistical_analysis")
_IQR_MULTIPLIER = 3.0
_RELATIVE_TOLERANCE = 1e-6
_MAX_EXAMPLES = 5
_MAX_NUMBERS_SHOWN = 6


class VerificationTool(Tool):
    def __init__(self, *, data_contract: dict | None = None, data_sha256: str | None = None, audit_directory=None, require_contract=False):
        # Host-supplied metadata only: model arguments cannot assert provenance.
        self.data_contract = data_contract
        self.data_sha256 = data_sha256
        self.audit_directory = audit_directory
        self.require_contract = require_contract

    name = "verification"
    description = (
        "Collect evidence about an earlier result instead of computing something new. "
        "mode='sensitivity': re-run an earlier analysis step unchanged on an alternative treatment of the "
        "data it used (drop_duplicates; exclude_outliers / drop_missing / drop_non_numeric for a column; "
        "keep_range for a column with low and high) and get both results, so you can see whether the "
        "result depends on that data-handling choice. mode='range_check': count the values of a column "
        "outside a valid range you state (low, high). mode='recompute': compute the same quantity again "
        "with another tool (tool + its arguments) and compare the numbers with the earlier step. "
        "It never changes the working dataset and never decides which result is right."
    )
    capabilities = ["sensitivity_analysis", "range_validation", "independent_recomputation"]
    required_arguments = ["mode"]
    output_description = (
        "sensitivity: both results, whether they differ, and how many rows the treatment removed; "
        "range_check: the number of values outside the range, with examples; "
        "recompute: whether the two computations agree, number by number."
    )
    estimated_cost = 0.2
    expected_reliability = 0.95

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "mode": {"type": "string", "enum": list(MODES) + (["contract_check"] if self.data_contract is not None else [])},
            "step": {"type": "integer", "description": "sensitivity / recompute: the earlier step to examine."},
            "treatment": {"type": "string", "enum": list(TREATMENTS), "description": "sensitivity only."},
            "column": {"type": "string", "description": "the column the treatment or range applies to."},
            "low": {"type": "number", "description": "keep_range / range_check: smallest valid value."},
            "high": {"type": "number", "description": "keep_range / range_check: largest valid value."},
            "tool": {"type": "string", "enum": list(RECOMPUTE_TOOLS), "description": "recompute: the second tool."},
            "arguments": {"type": "object", "description": "recompute: the second tool's arguments."},
        }

    def run(self, state: "AnalysisState", mode: str = "", **kwargs: Any) -> ToolResult:
        if mode == "contract_check" and self.data_contract is not None:
            from tools.data_contract import validate_contract

            if state.initial_dataframe is None:
                return self._error("original source frame unavailable")
            report = validate_contract(state.initial_dataframe, self.data_contract, data_sha256=self.data_sha256)
            if report["status"] == "invalid_contract":
                return self._error(report["error"])
            report.update(kind="contract_check", mode="contract_check", frame_scope="initial_dataframe")
            if self.audit_directory is not None:
                from tools.data_contract import write_audit
                report["artifact"] = write_audit(report, self.audit_directory)
            return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS,
                              summary="Source-data contract evidence; no deletion authorized and answer correctness not assessed",
                              data=report)
        if mode == "sensitivity":
            return self._sensitivity(state, **kwargs)
        if mode == "range_check":
            return self._range_check(state, **kwargs)
        if mode == "recompute":
            return self._recompute(state, **kwargs)
        return self._error(f"unknown mode {mode!r}; use one of {list(MODES)}")

    # ---- sensitivity -------------------------------------------------

    def _sensitivity(
        self,
        state: "AnalysisState",
        step: Any = None,
        treatment: str = "",
        column: str | None = None,
        low: Any = None,
        high: Any = None,
        **_: Any,
    ) -> ToolResult:
        target = _target(state, step, REPLAYABLE)
        if isinstance(target, str):
            return self._error(target)
        if treatment not in TREATMENTS:
            return self._error(f"unknown treatment {treatment!r}; use one of {list(TREATMENTS)}")
        frame = state.step_inputs.get(target.step)
        if frame is None:
            return self._error(f"the data step {target.step} ran on was not kept, so it cannot be replayed")
        treated = _treat(frame, treatment, column, low, high)
        if isinstance(treated, str):
            return self._error(treated)
        removed = len(frame) - len(treated)

        replay_original = _replay(state, target, frame)
        if not replay_original.ok:
            return self._error(f"step {target.step} could not be replayed on its own data: {replay_original.error}")
        replay_alternative = _replay(state, target, treated)
        if not replay_alternative.ok:
            return self._error(f"step {target.step} failed on the treated data: {replay_alternative.error}")

        original_numbers = _numbers(replay_original.data)
        alternative_numbers = _numbers(replay_alternative.data)
        changed = not _same_numbers(original_numbers, alternative_numbers)
        treatment_text = _treatment_text(treatment, column, low, high)
        data = {
            "kind": "sensitivity",
            "mode": "sensitivity",
            "step": target.step,
            "step_tool": target.tool_name,
            "treatment": treatment_text,
            "rows_before": len(frame),
            "rows_removed": removed,
            "changed": changed,
            "original": _result_value(replay_original.data),
            "alternative": _result_value(replay_alternative.data),
        }
        removed_facts = _removed_facts(frame, treated, column)
        if self.require_contract and self.data_contract is None:
            data["contract_evidence"] = {"status": "inconclusive", "reason": "no verified data contract supplied"}
        if self.data_contract is not None:
            from tools.data_contract import validate_contract, assess_removals, write_audit
            # Source positions are valid only when the replay input is identical
            # to the original frame; transformed inputs require explicit lineage.
            if state.initial_dataframe is None or not frame.equals(state.initial_dataframe):
                data["contract_evidence"] = {"status": "inconclusive", "reason": "source lineage unavailable"}
            else:
                report = validate_contract(frame, self.data_contract, data_sha256=self.data_sha256)
                positional = _treat(frame.reset_index(drop=True), treatment, column, low, high)
                removed_positions = [p for p in range(len(frame)) if p not in positional.index]
                evidence = assess_removals(report, self.data_contract, removed_positions)
                if self.audit_directory is not None:
                    evidence["artifact"] = write_audit({**report, "candidate_processing": evidence}, self.audit_directory)
                data["contract_evidence"] = evidence
        if removed_facts:
            data["removed_values"] = removed_facts
        if original_numbers and alternative_numbers:
            data["first_numbers"] = {
                "original": original_numbers[:_MAX_NUMBERS_SHOWN],
                "alternative": alternative_numbers[:_MAX_NUMBERS_SHOWN],
            }
        verdict = "changes" if changed else "does not change"
        summary = f"{treatment_text} removes {removed} of {len(frame)} rows and {verdict} the result of step {target.step}"
        return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)

    # ---- range check -------------------------------------------------

    def _range_check(self, state: "AnalysisState", column: str | None = None, low: Any = None, high: Any = None, **_: Any) -> ToolResult:
        frame = state.dataframe
        if not column or column not in frame.columns:
            return self._error(f"column {column!r} not in the working dataset; columns: {list(frame.columns)}")
        bounds = _bounds(low, high)
        if isinstance(bounds, str):
            return self._error(bounds)
        lo, hi = bounds
        values = pd.to_numeric(frame[column], errors="coerce")
        outside = values[(values < lo) | (values > hi)]
        n_non_numeric = int((values.isna() & frame[column].notna()).sum())
        data = {
            "kind": "range_check",
            "mode": "range_check",
            "column": column,
            "low": lo,
            "high": hi,
            "n_rows": len(frame),
            "n_outside": int(len(outside)),
            "examples": [format_number(float(v)) for v in outside.unique()[:_MAX_EXAMPLES]],
            "n_non_numeric": n_non_numeric,
        }
        summary = f"{len(outside)} of {len(frame)} values of {column!r} lie outside [{format_number(lo)}, {format_number(hi)}]"
        return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)

    # ---- recompute ---------------------------------------------------

    def _recompute(self, state: "AnalysisState", step: Any = None, tool: str = "", arguments: Any = None, **_: Any) -> ToolResult:
        target = _target(state, step, None)
        if isinstance(target, str):
            return self._error(target)
        if tool not in RECOMPUTE_TOOLS:
            return self._error(f"recompute needs 'tool', one of {list(RECOMPUTE_TOOLS)}")
        if not isinstance(arguments, dict) or not arguments:
            return self._error("recompute needs the second tool's 'arguments'")
        second = _tool(tool).run(_scratch_state(state, state.dataframe), **arguments)
        if not second.ok:
            return self._error(f"the second computation ({tool}) failed: {second.error}")

        # Compare like the round-3 cross-check: the same matching rules, no LLM.
        from agent.verifier import CrossCheckStrategy

        probe = _Probe(step=state.step_count, tool_name=tool, tool_input={"check_of": target.step}, data=second.data)
        comparison = CrossCheckStrategy().check(state, probe)
        agree = comparison.outcome == "pass"
        unable = comparison.outcome == "unable_to_check"
        data = {
            "kind": "recompute",
            "mode": "recompute",
            "step": target.step,
            "step_tool": target.tool_name,
            "second_tool": tool,
            "agree": None if unable else agree,
            "comparison": comparison.reason,
            "second_result": _result_value(second.data),
        }
        verdict = "could not be compared" if unable else ("agrees" if agree else "DISAGREES")
        summary = f"{tool} recomputation {verdict} with step {target.step} ({target.tool_name})"
        return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        mode = data.get("mode")
        if mode == "sensitivity":
            text = (
                f"step {data['step']} ({data['step_tool']}) re-run with {data['treatment']}: "
                f"{data['rows_removed']} of {data['rows_before']} rows removed; result "
                f"{'CHANGED' if data['changed'] else 'unchanged'}.\n"
                + (f"  removed values: {_removed_text(data['removed_values'])}\n" if data.get("removed_values") else "")
                + f"  as computed: {_short(data['original'])}\n"
                f"  with {data['treatment']}: {_short(data['alternative'])}"
            )
        elif mode == "range_check":
            text = (
                f"{data['n_outside']} of {data['n_rows']} values of {data['column']!r} outside "
                f"[{format_number(data['low'])}, {format_number(data['high'])}]"
                + (f"; e.g. {', '.join(data['examples'])}" if data["examples"] else "")
                + (f"; {data['n_non_numeric']} non-numeric entries" if data["n_non_numeric"] else "")
            )
        elif mode == "recompute":
            text = (
                f"{data['second_tool']} recomputation of step {data['step']} ({data['step_tool']}): "
                f"{'agree' if data['agree'] else ('cannot compare' if data['agree'] is None else 'DISAGREE')} "
                f"-- {data['comparison']}\n  second result: {_short(data['second_result'])}"
            )
        else:
            text = json.dumps(data, default=str)
        return text[:max_chars]


# ---- helpers ---------------------------------------------------------------


class _Probe:
    """Just enough of an ``Observation`` for ``CrossCheckStrategy.check``."""

    def __init__(self, step: int, tool_name: str, tool_input: dict, data: dict) -> None:
        self.step, self.tool_name, self.tool_input, self.data = step, tool_name, tool_input, data
        self.status = ToolStatus.SUCCESS


def _target(state: "AnalysisState", step: Any, tools: tuple[str, ...] | None):
    try:
        number = int(step)
    except (TypeError, ValueError):
        return f"'step' must be the number of an earlier step, got {step!r}"
    obs = next((o for o in state.observations if o.step == number), None)
    if obs is None or obs.step >= state.step_count:
        return f"there is no earlier step {number}"
    if obs.status is not ToolStatus.SUCCESS:
        return f"step {number} did not succeed, so there is no result to examine"
    if tools is not None and obs.tool_name not in tools:
        return f"step {number} is {obs.tool_name}; sensitivity can replay {list(tools)}"
    return obs


def _treat(frame: pd.DataFrame, treatment: str, column: str | None, low: Any, high: Any):
    if treatment == "drop_duplicates":
        return frame.drop_duplicates()
    if not column or column not in frame.columns:
        return f"treatment {treatment!r} needs a 'column' of the data; columns: {list(frame.columns)}"
    values = pd.to_numeric(frame[column], errors="coerce")
    if treatment == "exclude_outliers":
        present = values.dropna()
        if present.empty:
            return f"column {column!r} has no numeric values"
        q1, q3 = present.quantile(0.25), present.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - _IQR_MULTIPLIER * iqr, q3 + _IQR_MULTIPLIER * iqr
        return frame[~((values < lo) | (values > hi))]
    if treatment == "keep_range":
        bounds = _bounds(low, high)
        if isinstance(bounds, str):
            return bounds
        lo, hi = bounds
        return frame[values.isna() | values.between(lo, hi)]
    if treatment == "drop_missing":
        blank = frame[column].isna() | (frame[column].astype(str).str.strip() == "")
        return frame[~blank]
    if treatment == "drop_non_numeric":
        text = frame[column]
        non_numeric = values.isna() & text.notna() & (text.astype(str).str.strip() != "")
        return frame[~non_numeric]
    return f"unknown treatment {treatment!r}"


def _bounds(low: Any, high: Any):
    try:
        lo, hi = float(low), float(high)
    except (TypeError, ValueError):
        return "'low' and 'high' must both be numbers"
    if math.isnan(lo) or math.isnan(hi) or lo > hi:
        return "'low' must be a number not larger than 'high'"
    return lo, hi


def _treatment_text(treatment: str, column: str | None, low: Any, high: Any) -> str:
    if treatment == "drop_duplicates":
        return "drop_duplicates"
    if treatment == "keep_range":
        return f"keep_range({column}, {low}, {high})"
    return f"{treatment}({column})"


def _tool(name: str) -> Tool:
    from tools.registry import default_tools

    return next(t for t in default_tools() if t.name == name)


def _scratch_state(state: "AnalysisState", frame: pd.DataFrame) -> "AnalysisState":
    from agent.state import AnalysisState

    return AnalysisState(task=state.task, dataframe=frame.copy(), dataset_info=state.dataset_info)


def _replay(state: "AnalysisState", target, frame: pd.DataFrame) -> ToolResult:
    arguments = {k: v for k, v in target.tool_input.items() if k != "check_of"}
    return _tool(target.tool_name).run(_scratch_state(state, frame), **arguments)


_SKIP = {"code", "query", "stdout", "kind", "columns", "shape", "truncated", "premises", "check_of"}


def _numbers(data: dict[str, Any]) -> list[float]:
    found: list[float] = []

    def walk(value: Any, key: str | None = None) -> None:
        if key in _SKIP:
            return
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            if not (isinstance(value, float) and math.isnan(value)):
                found.append(float(value))
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)

    walk(data)
    return found


def _same_numbers(a: list[float], b: list[float]) -> bool:
    if len(a) != len(b):
        return False
    return all(math.isclose(x, y, rel_tol=_RELATIVE_TOLERANCE, abs_tol=1e-12) for x, y in zip(a, b))


def _result_value(data: dict[str, Any]) -> Any:
    shown = {k: v for k, v in data.items() if k not in _SKIP}
    if set(shown) == {"value"}:
        return shown["value"]
    return shown


def _short(value: Any, limit: int = 400) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _removed_facts(frame: pd.DataFrame, treated: pd.DataFrame, column: str | None) -> dict[str, Any] | None:
    """What the treatment removed, next to what it kept, in the treated column:
    facts for judging whether the removed values are plausible (round 4, A).
    Computed, not judged: no threshold here says "invalid"."""
    if not column or column not in frame.columns or len(treated) == len(frame):
        return None
    removed = frame.loc[frame.index.difference(treated.index), column]
    kept = pd.to_numeric(treated[column], errors="coerce").dropna()
    numeric_removed = pd.to_numeric(removed, errors="coerce").dropna()
    facts: dict[str, Any] = {
        "column": column,
        "n_removed": int(len(removed)),
        "examples": [str(v) for v in removed.astype(str).unique()[:_MAX_EXAMPLES]],
    }
    if not kept.empty:
        facts["kept_min"] = float(kept.min())
        facts["kept_median"] = float(kept.median())
        facts["kept_max"] = float(kept.max())
    if not numeric_removed.empty and not kept.empty:
        largest = float(numeric_removed.abs().max())
        scale = float(kept.abs().max())
        if scale > 0:
            facts["largest_removed_over_kept_max"] = largest / scale
    return facts


def _removed_text(facts: dict[str, Any]) -> str:
    text = f"{facts['n_removed']} in {facts['column']!r}, e.g. {', '.join(facts['examples'])}"
    if "kept_max" in facts:
        text += (
            f"; the kept values range {format_number(facts['kept_min'])} to {format_number(facts['kept_max'])} "
            f"(median {format_number(facts['kept_median'])})"
        )
    if "largest_removed_over_kept_max" in facts:
        text += f"; the largest removed value is {format_number(facts['largest_removed_over_kept_max'])} x the largest kept value"
    return text
