"""Verification (CLAUDE.md section 9).

Verification must not simply ask the LLM "is this correct?" -- it should
rely on executable, independently checkable procedures wherever possible.
This module implements a small set of composable strategies and a
``Verifier`` that runs the ones applicable to a given observation.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from agent.coverage import FindingCoverageCheck
from agent.answer_checks import (
    AnalysisDeclarationCheck,
    AnalysisSupportCheck,
    AnswerCheck,
    AnswerProvenanceCheck,
    NumericGroundingCheck,
)
from agent.declaration import unchecked_declaration
from agent.state import (
    OUTCOME_FAILURE,
    OUTCOME_LABELS,
    OUTCOME_PASS,
    OUTCOME_PASS_DISCLOSED,
    OUTCOME_UNABLE,
    OUTCOME_UNSTABLE,
    OUTCOMES_WORST_FIRST,
    PASSING_OUTCOMES,
    AnalysisState,
    VerificationResult,
    worst_outcome,
)
from tools.base import ToolStatus
from tools.python_analysis import PythonAnalysisTool

if TYPE_CHECKING:
    from agent.state import Observation


class VerificationStrategy(ABC):
    """One independently checkable verification procedure."""

    name: str

    @abstractmethod
    def applies_to(self, observation: "Observation") -> bool:
        """Whether this strategy has anything to check for this observation."""

    @abstractmethod
    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        ...


class ExecutionStatusStrategy(VerificationStrategy):
    """Fails verification outright if the tool itself reported an error."""

    name = "execution_status"

    def applies_to(self, observation: "Observation") -> bool:
        return True

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        if observation.status is ToolStatus.ERROR:
            return VerificationResult(
                passed=False,
                reason=f"tool execution failed: {observation.error}",
                method=self.name,
                evidence={"tool": observation.tool_name},
            )
        return VerificationResult(passed=True, reason="tool executed successfully", method=self.name)


class NumericConstraintStrategy(VerificationStrategy):
    """Checks known value-range constraints on statistical results
    (e.g. a correlation coefficient must lie in [-1, 1], a p-value in
    [0, 1]), and rejects NaN/Inf where a finite number is expected."""

    name = "numeric_constraint"

    _RANGE_CONSTRAINTS = {
        "r": (-1.0, 1.0),
        "p_value": (0.0, 1.0),
    }

    def applies_to(self, observation: "Observation") -> bool:
        return observation.status is ToolStatus.SUCCESS and bool(observation.data)

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        violations = []
        for key, value in observation.data.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
                violations.append(f"{key} is not finite ({value})")
                continue
            bounds = self._RANGE_CONSTRAINTS.get(key)
            if bounds and not (bounds[0] - 1e-9 <= value <= bounds[1] + 1e-9):
                violations.append(f"{key}={value} outside expected range {bounds}")

        if violations:
            return VerificationResult(
                passed=False,
                reason="; ".join(violations),
                method=self.name,
                evidence={"data": observation.data},
            )
        return VerificationResult(passed=True, reason="numeric outputs within expected ranges", method=self.name)


class RecomputationStrategy(VerificationStrategy):
    """Independently recomputes a subset of statistical_analysis results
    using a second, hand-written formula instead of trusting the same
    scipy call path twice -- a genuine independent-method check
    (CLAUDE.md section 9: 'comparing independent computation methods').

    ``confidence`` on the result is derived directly from the relative
    error between the two computations (1.0 = exact match), never
    fabricated.
    """

    name = "recomputation"
    _RELATIVE_TOLERANCE = 1e-6

    def applies_to(self, observation: "Observation") -> bool:
        return (
            observation.status is ToolStatus.SUCCESS
            and observation.tool_name == "statistical_analysis"
            and observation.tool_input.get("test") in {"pearsonr", "describe_ci"}
        )

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        test = observation.tool_input.get("test")
        columns = observation.tool_input.get("columns", [])
        df = state.dataframe

        try:
            if test == "pearsonr":
                sub = df[columns].dropna()
                x = sub[columns[0]].to_numpy(dtype=float)
                y = sub[columns[1]].to_numpy(dtype=float)
                manual_r = float(np.cov(x, y, ddof=1)[0, 1] / (np.std(x, ddof=1) * np.std(y, ddof=1)))
                reported_r = observation.data.get("r")
                return self._compare(manual_r, reported_r, "r")

            # describe_ci: recompute the mean directly, independent of the
            # scipy.stats call path used to build the confidence interval.
            values = df[columns[0]].dropna().to_numpy(dtype=float)
            manual_mean = float(np.mean(values))
            reported_mean = observation.data.get("mean")
            return self._compare(manual_mean, reported_mean, "mean")
        except Exception as exc:  # noqa: BLE001 - verification must never crash the agent
            # Nothing was recomputed, so nothing is known about the reported value.
            return VerificationResult(
                passed=False,
                reason=f"recomputation raised {type(exc).__name__}: {exc}",
                method=self.name,
                outcome=OUTCOME_UNABLE,
            )

    def _compare(self, manual: float, reported: float | None, label: str) -> VerificationResult:
        if reported is None:
            return VerificationResult(
                passed=False, reason=f"no reported {label} to compare against", method=self.name, outcome=OUTCOME_UNABLE
            )
        if np.isnan(manual) and isinstance(reported, float) and np.isnan(reported):
            # Both computations agree that the statistic does not exist. That is
            # not a disagreement between them, and it is not a pass either.
            return VerificationResult(
                passed=False,
                reason=(
                    f"{label} is undefined: the reported value and the independent recomputation are both NaN "
                    "(the statistic cannot be computed from this data, for example a constant column)"
                ),
                method=self.name,
                evidence={f"manual_{label}": manual, f"reported_{label}": reported, "undefined": True},
            )
        relative_error = abs(manual - reported) / max(1.0, abs(manual))
        ok = relative_error <= self._RELATIVE_TOLERANCE
        confidence = max(0.0, 1.0 - min(1.0, relative_error))
        return VerificationResult(
            passed=ok,
            reason=(
                f"manual {label}={manual:.6f} vs reported {label}={reported}"
                if ok
                else f"mismatch: manual {label}={manual:.6f} vs reported {label}={reported}"
            ),
            method=self.name,
            evidence={f"manual_{label}": manual, f"reported_{label}": reported},
            confidence=confidence,
        )


class SuspiciousOutputStrategy(VerificationStrategy):
    """Flags python_analysis results that are technically successful but
    almost never a real answer: ``None``/NaN, an empty result, or an
    aggregate with missing entries (the tool serializes NaN as ``None``).
    Row listings (dataframes) may legitimately contain missing cells, so
    only an *empty* dataframe is flagged."""

    name = "suspicious_output"

    def applies_to(self, observation: "Observation") -> bool:
        return observation.status is ToolStatus.SUCCESS and observation.tool_name == "python_analysis"

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        kind = observation.data.get("kind")
        value = observation.data.get("value")
        problem: str | None = None
        if value is None and observation.data.get("no_result") and _changed_working_dataset(state, observation):
            # The snippet's product is the cleaned dataset, not a value: there
            # is no result to judge. (A NaN or empty result is still judged below.)
            return VerificationResult(
                passed=False,
                reason="the snippet returned no result (None) and changed the working dataset; there is no result value to check",
                method=self.name,
                evidence={"kind": kind, "changed_working_dataset": True},
                outcome=OUTCOME_UNABLE,
            )
        if value is None:
            problem = "result is None/NaN (code may not have computed what was intended)"
        elif kind == "dataframe":
            shape = observation.data.get("shape") or [0, 0]
            if shape[0] == 0 or shape[1] == 0:
                problem = "result is an empty dataframe"
        elif isinstance(value, (list, dict, str)) and len(value) == 0:
            problem = "result is empty"
        elif kind in ("series", "dict") and isinstance(value, dict) and any(v is None for v in value.values()):
            problem = "result contains NaN/missing entries (e.g. an unhandled missing or non-numeric value)"

        if problem:
            return VerificationResult(passed=False, reason=problem, method=self.name, evidence={"kind": kind})
        return VerificationResult(passed=True, reason="output looks like a real result", method=self.name)


class DuplicateSensitivityStrategy(VerificationStrategy):
    """Re-runs a python_analysis snippet on the dataset with exact duplicate
    rows removed. If the result changes, the answer silently depends on how
    duplicates are treated -- the kind of unhandled data-quality problem the
    proposal's controlled tasks inject. Passes when the dataset has no
    duplicates, the code already calls ``drop_duplicates``, or the call says
    duplicates are counted on purpose (``keep_duplicates=true``): that is the
    agent's explicit decision, and it is recorded in the evidence.

    DECISION[D4]: this treats *unacknowledged* duplicates as an error. If a
    task legitimately wants duplicates counted, disable it via
    ``AgentConfig.disabled_verification_checks``.
    """

    name = "duplicate_sensitivity"
    _EVIDENCE_CHARS = 300

    def applies_to(self, observation: "Observation") -> bool:
        return (
            observation.status is ToolStatus.SUCCESS
            and observation.tool_name == "python_analysis"
            and isinstance(observation.tool_input.get("code"), str)
        )

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        code = observation.tool_input["code"]
        # The frame the snippet ran on. By verification time the executor has
        # already swapped in the snippet's output as the working dataset.
        frame = state.last_input_dataframe if state.last_input_dataframe is not None else state.dataframe
        n_duplicates = int(frame.duplicated().sum())
        if n_duplicates == 0:
            return VerificationResult(passed=True, reason="dataset has no exact duplicate rows", method=self.name)
        if "drop_duplicates" in code:
            return VerificationResult(passed=True, reason="code already handles duplicate rows", method=self.name)

        deduplicated = AnalysisState(task=state.task, dataframe=frame.drop_duplicates())
        rerun = PythonAnalysisTool().run(deduplicated, code=code)
        if not rerun.ok:
            return VerificationResult(
                passed=False,
                reason=f"could not re-run on deduplicated data ({rerun.error}); the duplicate check was not done",
                method=self.name,
                evidence={"n_duplicate_rows": n_duplicates},
                outcome=OUTCOME_UNABLE,
            )

        original, without_duplicates = observation.data.get("value"), rerun.data.get("value")
        if _same_value(original, without_duplicates):
            return VerificationResult(
                passed=True,
                reason=f"result is unchanged after removing {n_duplicates} duplicate rows",
                method=self.name,
            )
        evidence = {
            "n_duplicate_rows": n_duplicates,
            "original": _clip(original, self._EVIDENCE_CHARS),
            "without_duplicates": _clip(without_duplicates, self._EVIDENCE_CHARS),
        }
        if _is_number(original) and _is_number(without_duplicates):
            difference = abs(float(original) - float(without_duplicates))
            evidence["absolute_difference"] = difference
            evidence["relative_difference"] = difference / max(abs(float(original)), 1e-12)
        if observation.tool_input.get("keep_duplicates") is True:
            return VerificationResult(
                passed=True,
                outcome=OUTCOME_PASS_DISCLOSED,
                reason=(
                    f"result depends on {n_duplicates} exact duplicate rows; the call states they are "
                    "counted on purpose (keep_duplicates)"
                ),
                method=self.name,
                evidence={**evidence, "keep_duplicates": True},
            )
        # The result is sensitive to this choice; that alone does not make it wrong.
        return VerificationResult(
            passed=False,
            outcome=OUTCOME_UNSTABLE,
            reason=(
                f"result changes when {n_duplicates} exact duplicate rows are removed; "
                "remove them (e.g. drop_duplicates), or, if the task wants duplicate rows counted, "
                "repeat the call with keep_duplicates=true"
            ),
            method=self.name,
            evidence=evidence,
        )


class CrossCheckStrategy(VerificationStrategy):
    """Compares a result with an independent computation of the same quantity.

    A call whose arguments carry ``check_of`` (the step number of an earlier
    result) is compared with that result. No LLM is involved. The agent chooses
    which second tool to recompute with (for example ``sql_analysis`` against
    ``python_analysis``); this strategy only checks that the two agree.

    Either result may be one number, a set of named numbers (a pandas Series, a
    dict) or a table (SQL rows, a dataframe). The numbers are compared like this:

    1. A number has a name when its result gives it one: a Series/dict key, a
       table's row label (its non-numeric cells), or a column name of a one-row
       table. Numbers that carry the same name in both results must agree; if any
       such pair exists, the check is decided by those pairs alone.
    2. If no name is shared, the numbers are compared by value: every number of
       the result with fewer numbers must also occur in the other one.

    Two numbers agree within a small relative tolerance.
    """

    name = "cross_check"
    _RELATIVE_TOLERANCE = 1e-6
    _MAX_LISTED = 5

    def applies_to(self, observation: "Observation") -> bool:
        return observation.status is ToolStatus.SUCCESS and observation.tool_input.get("check_of") is not None

    def check(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        try:
            reference_step = int(observation.tool_input["check_of"])
        except (TypeError, ValueError):
            return self._unable(f"check_of must be a step number, got {observation.tool_input['check_of']!r}")

        reference = next(
            (o for o in state.observations if o.step == reference_step and o.status is ToolStatus.SUCCESS),
            None,
        )
        if reference is None or reference.step >= observation.step:
            return self._unable(f"no earlier successful result at step {reference_step} to check against")

        reference_numbers, checked_numbers = _named_numbers(reference.data), _named_numbers(observation.data)
        if not reference_numbers or not checked_numbers:
            return self._unable(
                f"cross-check needs numbers on both sides; step {reference_step} gives "
                f"{reference.data.get('kind')} with {len(reference_numbers)} number(s), this step gives "
                f"{observation.data.get('kind')} with {len(checked_numbers)} number(s)"
            )

        pairs, missing = self._match(reference_numbers, checked_numbers)
        disagreements = [p for p in pairs if not self._agree(p["reference"], p["checked"])]
        evidence = {
            "reference_step": reference_step,
            "reference_tool": reference.tool_name,
            "reference_value": reference.data.get("value") if _is_number(reference.data.get("value")) else None,
            "checked_tool": observation.tool_name,
            "checked_value": observation.data.get("value") if _is_number(observation.data.get("value")) else None,
            "compared": pairs[:50],
            "without_counterpart": missing[:50],
            # How much of each result the comparison covered: numbers that have
            # no partner in the other result are not compared at all.
            "n_reference_numbers": len(reference_numbers),
            "n_checked_numbers": len(checked_numbers),
            "n_compared": len(pairs),
        }
        source = f"step {reference_step} ({reference.tool_name})"
        if disagreements:
            listed = "; ".join(
                f"{source} gives {p['reference']}, {observation.tool_name} gives {p['checked']}"
                + (f" for {p['name']!r}" if p["name"] else "")
                for p in disagreements[: self._MAX_LISTED]
            )
            return VerificationResult(
                passed=False, reason=f"disagreement: {listed}", method=self.name, evidence=evidence, confidence=0.0
            )
        if missing and len(reference_numbers) > 1 and len(checked_numbers) > 1:
            # Several unnamed numbers on both sides: there is no way to tell which
            # number of one result corresponds to which number of the other.
            return VerificationResult(
                passed=False,
                reason=(
                    f"the two results could not be paired: no names are shared and {missing[: self._MAX_LISTED]} "
                    f"has no equal value in the other result ({source} against {observation.tool_name})"
                ),
                method=self.name,
                evidence=evidence,
                outcome=OUTCOME_UNABLE,
            )
        if missing:
            return VerificationResult(
                passed=False,
                reason=(
                    f"disagreement: {missing[: self._MAX_LISTED]} has no equal value in the other result "
                    f"({source} against {observation.tool_name}); no names are shared, so values were compared"
                ),
                method=self.name,
                evidence=evidence,
                confidence=0.0,
            )
        compared = ", ".join(
            (f"{p['name']}={p['checked']}" if p["name"] else str(p["checked"])) for p in pairs[: self._MAX_LISTED]
        )
        larger_side = max(len(reference_numbers), len(checked_numbers))
        coverage = "" if len(pairs) >= larger_side else f" ({len(pairs)} compared; the larger result has {larger_side} numbers)"
        return VerificationResult(
            passed=True,
            reason=f"agrees with {source} on {len(pairs)} value(s): {compared}{coverage}",
            method=self.name,
            evidence=evidence,
            confidence=1.0,
        )

    def _match(
        self, reference: list[tuple[list[str], float]], checked: list[tuple[list[str], float]]
    ) -> tuple[list[dict[str, Any]], list[float]]:
        """The pairs of numbers to compare, and the numbers left without a counterpart."""
        by_name: dict[str, float] = {}
        for names, value in reference:
            for name in names:
                by_name.setdefault(name, value)
        named: dict[str, dict[str, Any]] = {}
        for names, value in checked:
            name = next((n for n in names if n in by_name), None)
            if name is not None:
                named.setdefault(name, {"name": name, "reference": by_name[name], "checked": value})
        if named:
            return list(named.values()), []

        reference_values, checked_values = [v for _, v in reference], [v for _, v in checked]
        if len(reference_values) == 1 and len(checked_values) == 1:  # two single numbers are always one pair
            return [{"name": "", "reference": reference_values[0], "checked": checked_values[0]}], []

        reference_is_smaller = len(reference_values) <= len(checked_values)
        smaller, larger = (reference_values, checked_values) if reference_is_smaller else (checked_values, reference_values)
        pairs, missing = [], []
        for value in smaller:
            match = next((other for other in larger if self._agree(value, other)), None)
            if match is None:
                missing.append(value)
            elif reference_is_smaller:
                pairs.append({"name": "", "reference": value, "checked": match})
            else:
                pairs.append({"name": "", "reference": match, "checked": value})
        return pairs, missing

    def _agree(self, a: float, b: float) -> bool:
        return math.isclose(float(a), float(b), rel_tol=self._RELATIVE_TOLERANCE, abs_tol=1e-9)

    def _unable(self, reason: str) -> VerificationResult:
        """Nothing was compared, so this says nothing about either result."""
        return VerificationResult(passed=False, reason=reason, method=self.name, outcome=OUTCOME_UNABLE)


def _changed_working_dataset(state: "AnalysisState", observation: "Observation") -> bool:
    return any(change["step"] == observation.step for change in state.working_frame_changes)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _named_numbers(data: dict[str, Any]) -> list[tuple[list[str], float]]:
    """Every number in a tool result, each with the names it can be looked up by
    (lower-cased; an empty list when the result gives the number no name)."""
    kind, value = data.get("kind"), data.get("value")
    if _is_number(value):
        return [([], value)]
    if kind == "rows" and isinstance(value, list):  # sql_analysis: column names + rows
        return _table_numbers([str(c) for c in data.get("columns", [])], value)
    if kind == "dataframe" and isinstance(value, dict):  # python_analysis: column -> values
        columns = list(value)
        n_rows = min((len(v) for v in value.values()), default=0)
        return _table_numbers(columns, [[value[c][i] for c in columns] for i in range(n_rows)])
    if isinstance(value, dict):  # a Series or a dict
        return [([_name(key)], v) for key, v in value.items() if _is_number(v)]
    if isinstance(value, list):
        return [([], v) for v in value if _is_number(v)]
    return []


def _table_numbers(columns: list[str], rows: list[list[Any]]) -> list[tuple[list[str], float]]:
    """A column is numeric if every cell is a number or empty; the other cells of
    a row are its label."""
    width = len(columns)
    rows = [row for row in rows if len(row) == width]
    numeric = [
        i
        for i in range(width)
        if any(_is_number(row[i]) for row in rows) and all(_is_number(row[i]) or row[i] is None for row in rows)
    ]
    labels = [i for i in range(width) if i not in numeric]
    numbers = []
    for row in rows:
        row_label = " | ".join(_name(row[i]) for i in labels)
        for i in numeric:
            if not _is_number(row[i]):
                continue
            names = []
            if row_label and len(numeric) == 1:
                names.append(row_label)
            if row_label:
                names.append(f"{row_label} | {_name(columns[i])}")
            if len(rows) == 1:
                names.append(_name(columns[i]))
            numbers.append((names, row[i]))
    return numbers


def _name(value: Any) -> str:
    return str(value).strip().lower()


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    return a == b


def _clip(value: Any, limit: int) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


class Verifier:
    """Runs all applicable strategies and combines them into one result.

    ``verify`` checks one tool observation; ``verify_final`` checks a
    candidate final answer against the whole trajectory. ``disabled`` names
    checks to switch off (for ablations / task-specific exceptions)."""

    def __init__(
        self,
        strategies: list[VerificationStrategy] | None = None,
        answer_checks: list[AnswerCheck] | None = None,
        disabled: set[str] | None = None,
        finding_coverage: bool = False,
    ) -> None:
        disabled = disabled or set()
        self.strategies = [
            s
            for s in (
                strategies
                or [
                    ExecutionStatusStrategy(),
                    NumericConstraintStrategy(),
                    RecomputationStrategy(),
                    SuspiciousOutputStrategy(),
                    DuplicateSensitivityStrategy(),
                    CrossCheckStrategy(),
                ]
            )
            if s.name not in disabled
        ]
        self.answer_checks = [
            c
            for c in (answer_checks or [AnalysisSupportCheck(), AnswerProvenanceCheck(), NumericGroundingCheck()])
            if c.name not in disabled
        ]
        self.declaration_check = None if AnalysisDeclarationCheck.name in disabled else AnalysisDeclarationCheck()
        # A7 is opt-in (added after freeze-v2): off, every check behaves exactly as in the formal experiment.
        self.coverage_check = FindingCoverageCheck() if finding_coverage and FindingCoverageCheck.name not in disabled else None

    def verify(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        applied = [s.check(state, observation) for s in self.strategies if s.applies_to(observation)]
        return _combine(applied, empty_reason="no applicable verification strategy")

    def verify_final(
        self,
        state: "AnalysisState",
        answer: str,
        source_steps: list[int] | None = None,
        analysis: dict[str, Any] | None = None,
        data_handling: list[dict[str, str]] | None = None,
    ) -> VerificationResult:
        """``source_steps``: the steps the model declared as the answer's source.
        ``analysis``: what it declared about how the answer was computed.
        The combined result carries the provenance record (declared, verified
        and inferred steps kept apart) in ``evidence["provenance"]`` and the
        declaration record in ``evidence["declaration"]``.

        The declaration is checked against the source steps provenance
        verified, and joins the combination only when it is contradicted."""
        applied = [c.check(state, answer, source_steps) for c in self.answer_checks]
        record = next((r.evidence["provenance"] for r in applied if "provenance" in r.evidence), None)
        if self.declaration_check is None:
            declaration = unchecked_declaration(analysis)
        else:
            verified_steps = list((record or {}).get("verified_source_steps") or [])
            declaration, contradiction = self.declaration_check.check(state, analysis, verified_steps)
            if contradiction is not None:
                applied.append(contradiction)
        if self.coverage_check is not None:
            # A7: flagged columns the answer's chain uses need a stated handling.
            verified_steps = list((record or {}).get("verified_source_steps") or [])
            applied.append(self.coverage_check.check(state, verified_steps, data_handling))
        combined = _combine(applied, empty_reason="no final-answer checks enabled")
        combined.evidence = {**combined.evidence, "declaration": declaration}
        if record is not None:
            combined.evidence = {**combined.evidence, "provenance": record}
        return combined


def _combine(applied: list[VerificationResult], empty_reason: str) -> VerificationResult:
    if not applied:
        return VerificationResult(passed=True, reason=empty_reason, method="none")

    # Every check that did not plainly pass, worst first (the order checks ran in is kept within one outcome).
    notable = sorted((r for r in applied if r.outcome != OUTCOME_PASS), key=lambda r: OUTCOMES_WORST_FIRST.index(r.outcome))
    issues = [{"method": r.method, "outcome": r.outcome, "reason": r.reason} for r in notable]
    outcome = worst_outcome([r.outcome for r in applied])

    if outcome in PASSING_OUTCOMES:
        confidences = [r.confidence for r in applied if r.confidence is not None]
        reason = "passed all applicable checks: " + ", ".join(r.method for r in applied)
        if notable:
            reason += "; sensitivity disclosed: " + "; ".join(r.reason for r in notable)
        return VerificationResult(
            passed=True,
            reason=reason,
            method="+".join(r.method for r in applied),
            evidence={"disclosed": [r.evidence for r in notable]} if notable else {},
            confidence=(min(confidences) if confidences else None),
            outcome=outcome,
            issues=issues,
        )

    # The worst problem names the result; all reasons are kept so that one
    # revision can address every problem instead of discovering them one at a time.
    first = notable[0]
    reason = first.reason
    if len(notable) > 1:
        reason = "; ".join(f"[{r.method}: {OUTCOME_LABELS[r.outcome]}] {r.reason}" for r in notable)
    return VerificationResult(
        passed=False,
        reason=reason,
        method=first.method,
        evidence={
            "failed_checks": [r.method for r in notable if r.outcome == OUTCOME_FAILURE],
            "unstable_checks": [r.method for r in notable if r.outcome == OUTCOME_UNSTABLE],
            "unable_checks": [r.method for r in notable if r.outcome == OUTCOME_UNABLE],
            "details": [r.evidence for r in notable],
        },
        confidence=first.confidence,
        outcome=outcome,
        issues=issues,
    )
