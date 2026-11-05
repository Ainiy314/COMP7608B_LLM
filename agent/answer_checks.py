"""Final-answer verification checks (CLAUDE.md section 9: "checking whether a
conclusion is supported by intermediate results").

Step-level strategies in ``agent/verifier.py`` check one tool observation;
these checks look at a *candidate final answer* against everything the
trajectory has computed. Both are executable, LLM-free procedures.

Three checks (RELIABILITY.md sections 3 and 8):

* ``answer_support``    -- there is an answer and some tool ran successfully;
* ``answer_provenance`` -- the steps the model names as its source really
  returned what the answer states, and nothing in their chain stands against it;
* ``answer_grounding``  -- every number is something a step returned (or a
  number the task itself states).

Passing them means the answer can be traced to executed steps. It does not
mean the answer is correct.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from agent.declaration import CHECK_NAME as DECLARATION_CHECK_NAME
from agent.declaration import CONTRADICTED, check_declaration
from agent.numbers import NumberMention, evidence_values, extract_numbers, is_supported
from agent.provenance import output_values, trace_answer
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
    def check(self, state: "AnalysisState", answer: str, source_steps: list[int] | None = None) -> VerificationResult:
        """``source_steps`` is what the model declared as the answer's source
        (``None`` when it declared nothing). Only the provenance check uses it."""


class AnalysisSupportCheck(AnswerCheck):
    """There is an answer, and it rests on at least one successful tool run.

    Which steps the answer rests on, and whether a failed or unstable step
    stands against it, is decided by ``AnswerProvenanceCheck``. (This check
    used to reject an answer whenever the most recent step had failed, even
    when the answer did not depend on that step.)"""

    name = "answer_support"

    def check(self, state: "AnalysisState", answer: str, source_steps: list[int] | None = None) -> VerificationResult:
        if not answer.strip():
            return VerificationResult(passed=False, reason="the final answer is empty", method=self.name)

        if not any(o.status is ToolStatus.SUCCESS for o in state.observations):
            return VerificationResult(
                passed=False,
                reason="answer given without any successful tool analysis to support it",
                method=self.name,
                evidence={"n_observations": len(state.observations)},
            )

        return VerificationResult(passed=True, reason="answer follows at least one successful tool run", method=self.name)


class AnswerProvenanceCheck(AnswerCheck):
    """The answer's source: the steps the model declares must exist, must have
    returned what the answer states, and their chain must be free of
    unresolved problems (``agent/provenance.py``).

    * declared step missing or errored, a number returned only by a step that
      was not declared (source conflict), or a failure in the chain -> failure;
    * an unstable step in the chain -> unstable;
    * nothing declared, or nothing in the answer can be tied to the declared
      steps' output -> unable to check ("source undetermined"): the answer is
      neither rejected nor reported as a pass;
    * otherwise pass (or pass with a disclosed sensitivity from the chain).

    A failure outside the chain does not count against the answer. The whole
    record -- declared, verified and inferred steps kept apart -- is returned
    in ``evidence["provenance"]``."""

    name = "answer_provenance"

    def check(self, state: "AnalysisState", answer: str, source_steps: list[int] | None = None) -> VerificationResult:
        record = trace_answer(state, answer, source_steps, _is_exempt)
        outcome = record["outcome"]
        if record["reasons"]:
            reason = "; ".join(record["reasons"])
        else:
            reason = f"the declared source step(s) {record['verified_source_steps']} returned what the answer states"
            if record["disclosed_steps"]:
                reason += f"; step(s) {record['disclosed_steps']} rest on a stated data-handling choice"
        return VerificationResult(
            passed=False, reason=reason, method=self.name, evidence={"provenance": record}, outcome=outcome
        )


class NumericGroundingCheck(AnswerCheck):
    """Every non-trivial number the answer states must be something a
    successful step **returned** (up to the rounding the answer uses), or a
    number the task itself states.

    What was sent to a tool -- the code, the query -- is not a result: a
    number that only occurs there was typed by the model, not computed. A
    number repeated from the task is allowed and is reported separately
    (``task_numbers``); it is not a computed result either. Which step a
    number belongs to is the provenance check's question, not this one's.
    ``confidence`` is the fraction of checked numbers that were grounded.
    """

    name = "answer_grounding"

    def check(self, state: "AnalysisState", answer: str, source_steps: list[int] | None = None) -> VerificationResult:
        returned: list[float] = []
        for obs in state.observations:
            if obs.status is ToolStatus.SUCCESS:
                returned.extend(output_values(obs))
        task_values = evidence_values([state.task])

        checked = [m for m in extract_numbers(answer) if not _is_exempt(m)]
        if not checked:
            return VerificationResult(passed=True, reason="answer states no numbers that need a source", method=self.name)

        computed = [m for m in checked if is_supported(m, returned)]
        from_task = [m.text for m in checked if m not in computed and is_supported(m, task_values)]
        unsupported = [m.text for m in checked if m not in computed and m.text not in from_task]
        confidence = 1.0 - len(unsupported) / len(checked)
        evidence = {"n_checked": len(checked), "n_computed": len(computed), "task_numbers": from_task}
        if unsupported:
            return VerificationResult(
                passed=False,
                reason=(
                    f"answer states numbers that no step returned: {unsupported} "
                    "(a number in code, in a query or recalled from memory is not a computed result)"
                ),
                method=self.name,
                evidence={**evidence, "unsupported_numbers": unsupported},
                confidence=confidence,
            )
        quoted = f"; {len(from_task)} repeated from the task" if from_task else ""
        return VerificationResult(
            passed=True,
            reason=f"{len(computed)} of {len(checked)} stated numbers were returned by a step{quoted}",
            method=self.name,
            evidence=evidence,
            confidence=confidence,
        )


class AnalysisDeclarationCheck:
    """What the model declared about how the answer was computed, against the
    run record (``agent/declaration.py``).

    Unlike the checks above it does not always produce a check result. It
    returns the declaration record, and a failed result **only** when the
    declaration is contradicted by structured evidence. A declaration that is
    missing, cannot be verified or is consistent takes no part in the answer's
    outcome: it is neither a pass nor a failure, only a recorded status."""

    name = DECLARATION_CHECK_NAME

    def check(
        self, state: "AnalysisState", declared: dict | None, verified_source_steps: list[int]
    ) -> tuple[dict, VerificationResult | None]:
        record = check_declaration(state, declared, verified_source_steps)
        if record["status"] != CONTRADICTED:
            return record, None
        reason = "the declared analysis contradicts the run record: " + "; ".join(record["contradictions"])
        return record, VerificationResult(passed=False, reason=reason, method=self.name, evidence={"declaration": record})


def _is_exempt(mention: NumberMention) -> bool:
    if mention.is_percent and mention.value in _CONVENTIONAL_CONFIDENCE_PERCENT:
        return True
    if abs(mention.value) in _CONVENTIONAL_THRESHOLDS:
        return True
    return float(mention.value).is_integer() and abs(mention.value) <= SMALL_INTEGER_LIMIT and not mention.is_percent
