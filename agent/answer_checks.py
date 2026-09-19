"""Final-answer verification checks (CLAUDE.md section 9: "checking whether a
conclusion is supported by intermediate results").

Step-level strategies in ``agent/verifier.py`` check one tool observation;
these checks look at a *candidate final answer* against everything the
trajectory has computed. Both are executable, LLM-free procedures.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from agent.numbers import NumberMention, evidence_values, extract_numbers, is_supported
from agent.state import VerificationResult
from tools.base import ToolStatus

if TYPE_CHECKING:
    from agent.state import AnalysisState

# DECISION[D4]: which numbers in an answer need a source. Integers up to this
# magnitude ("top 3", "2 groups") and conventional significance thresholds are
# not checked; everything else must appear in a tool output (up to rounding).
SMALL_INTEGER_LIMIT = 10
_CONVENTIONAL_THRESHOLDS = {0.1, 0.05, 0.01, 0.001, 0.0001}
_CONVENTIONAL_CONFIDENCE_PERCENT = {90.0, 95.0, 99.0}


class AnswerCheck(ABC):
    """One independently checkable procedure over a candidate final answer."""

    name: str

    @abstractmethod
    def check(self, state: "AnalysisState", answer: str) -> VerificationResult: ...


class AnalysisSupportCheck(AnswerCheck):
    """The answer must rest on at least one successful tool run, and must not
    be given while the most recent tool step is still an unresolved
    verification failure."""

    name = "answer_support"

    def check(self, state: "AnalysisState", answer: str) -> VerificationResult:
        if not answer.strip():
            return VerificationResult(passed=False, reason="the final answer is empty", method=self.name)

        if not any(o.status is ToolStatus.SUCCESS for o in state.observations):
            return VerificationResult(
                passed=False,
                reason="answer given without any successful tool analysis to support it",
                method=self.name,
                evidence={"n_observations": len(state.observations)},
            )

        step_verifications = [v for v in state.verifications if v.scope == "step"]
        last_observation = state.last_observation
        if (
            step_verifications
            and last_observation is not None
            and not step_verifications[-1].passed
            and step_verifications[-1].step >= last_observation.step
        ):
            return VerificationResult(
                passed=False,
                reason=(
                    f"the latest analysis step ({last_observation.step}) failed verification "
                    f"({step_verifications[-1].reason}) and was not redone"
                ),
                method=self.name,
                evidence={"failed_step": last_observation.step},
            )
        return VerificationResult(passed=True, reason="answer is backed by verified tool output", method=self.name)


class NumericGroundingCheck(AnswerCheck):
    """Every non-trivial number the answer states must appear in the task or
    in some tool input/output (up to the rounding the answer uses).

    A number that appears nowhere was not computed by a tool -- it was
    recalled or mentally derived by the LLM, which is exactly the error mode
    this check exists to catch. ``confidence`` is the fraction of checked
    numbers that were grounded.
    """

    name = "answer_grounding"

    def check(self, state: "AnalysisState", answer: str) -> VerificationResult:
        sources = [state.task]
        for obs in state.observations:
            if obs.status is ToolStatus.SUCCESS:
                sources.append(json.dumps(obs.tool_input, default=str))
                sources.append(obs.summary)
                sources.append(json.dumps(obs.data, default=str))
        evidence = evidence_values(sources)

        checked = [m for m in extract_numbers(answer) if not _is_exempt(m)]
        if not checked:
            return VerificationResult(passed=True, reason="answer states no numbers that need a source", method=self.name)

        unsupported = [m.text for m in checked if not is_supported(m, evidence)]
        confidence = 1.0 - len(unsupported) / len(checked)
        if unsupported:
            return VerificationResult(
                passed=False,
                reason=f"answer states numbers not found in any tool output: {unsupported}",
                method=self.name,
                evidence={"unsupported_numbers": unsupported, "n_checked": len(checked)},
                confidence=confidence,
            )
        return VerificationResult(
            passed=True,
            reason=f"all {len(checked)} stated numbers are found in tool outputs",
            method=self.name,
            evidence={"n_checked": len(checked)},
            confidence=confidence,
        )


def _is_exempt(mention: NumberMention) -> bool:
    if mention.is_percent and mention.value in _CONVENTIONAL_CONFIDENCE_PERCENT:
        return True
    if abs(mention.value) in _CONVENTIONAL_THRESHOLDS:
        return True
    return float(mention.value).is_integer() and abs(mention.value) <= SMALL_INTEGER_LIMIT and not mention.is_percent
