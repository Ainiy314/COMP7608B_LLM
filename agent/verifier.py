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

from agent.answer_checks import AnalysisSupportCheck, AnswerCheck, NumericGroundingCheck
from agent.state import AnalysisState, VerificationResult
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
            return VerificationResult(
                passed=False, reason=f"recomputation raised {type(exc).__name__}: {exc}", method=self.name
            )

    def _compare(self, manual: float, reported: float | None, label: str) -> VerificationResult:
        if reported is None:
            return VerificationResult(
                passed=False, reason=f"no reported {label} to compare against", method=self.name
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
    duplicates or the code already calls ``drop_duplicates``.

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
        n_duplicates = int(state.dataframe.duplicated().sum())
        if n_duplicates == 0:
            return VerificationResult(passed=True, reason="dataset has no exact duplicate rows", method=self.name)
        if "drop_duplicates" in code:
            return VerificationResult(passed=True, reason="code already handles duplicate rows", method=self.name)

        deduplicated = AnalysisState(task=state.task, dataframe=state.dataframe.drop_duplicates())
        rerun = PythonAnalysisTool().run(deduplicated, code=code)
        if not rerun.ok:
            return VerificationResult(
                passed=True,
                reason=f"could not re-run on deduplicated data ({rerun.error}); duplicate check skipped",
                method=self.name,
            )

        original, without_duplicates = observation.data.get("value"), rerun.data.get("value")
        if _same_value(original, without_duplicates):
            return VerificationResult(
                passed=True,
                reason=f"result is unchanged after removing {n_duplicates} duplicate rows",
                method=self.name,
            )
        return VerificationResult(
            passed=False,
            reason=(
                f"result changes when {n_duplicates} exact duplicate rows are removed; "
                "handle duplicates explicitly (e.g. drop_duplicates) or justify counting them"
            ),
            method=self.name,
            evidence={
                "n_duplicate_rows": n_duplicates,
                "original": _clip(original, self._EVIDENCE_CHARS),
                "without_duplicates": _clip(without_duplicates, self._EVIDENCE_CHARS),
            },
        )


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
                ]
            )
            if s.name not in disabled
        ]
        self.answer_checks = [
            c for c in (answer_checks or [AnalysisSupportCheck(), NumericGroundingCheck()]) if c.name not in disabled
        ]

    def verify(self, state: "AnalysisState", observation: "Observation") -> VerificationResult:
        applied = [s.check(state, observation) for s in self.strategies if s.applies_to(observation)]
        return _combine(applied, empty_reason="no applicable verification strategy")

    def verify_final(self, state: "AnalysisState", answer: str) -> VerificationResult:
        applied = [c.check(state, answer) for c in self.answer_checks]
        return _combine(applied, empty_reason="no final-answer checks enabled")


def _combine(applied: list[VerificationResult], empty_reason: str) -> VerificationResult:
    if not applied:
        return VerificationResult(passed=True, reason=empty_reason, method="none")

    failures = [r for r in applied if not r.passed]
    if failures:
        first = failures[0]
        return VerificationResult(
            passed=False,
            reason=first.reason,
            method=first.method,
            evidence={"failed_checks": [f.method for f in failures], "details": [r.evidence for r in failures]},
            confidence=first.confidence,
        )

    confidences = [r.confidence for r in applied if r.confidence is not None]
    return VerificationResult(
        passed=True,
        reason="passed all applicable checks: " + ", ".join(r.method for r in applied),
        method="+".join(r.method for r in applied),
        evidence={},
        confidence=(min(confidences) if confidences else None),
    )
