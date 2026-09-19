"""Adaptive revision (CLAUDE.md section 10).

The reviser does not itself pick the next tool or arguments -- per the
CLAUDE.md section 3 workflow diagram ("Verification -> FAIL -> Adaptive
Revision -> Dynamic Tool Selection -> ..."), a revision hands control
back to :class:`~agent.selector.ToolSelector`, which re-selects with the
failure now visible in ``AnalysisState.summary_for_llm()``. That keeps
the tool/argument-picking algorithm in exactly one place (the selector)
instead of duplicating it here.

What ``Reviser`` *does* decide, deterministically:

* whether another attempt is worthwhile at all (bounded by
  ``max_revisions`` -- CLAUDE.md section 10's explicit termination
  condition to prevent infinite loops);
* a short, interpretable strategy label describing what kind of recovery
  is being attempted, recorded in the trajectory for later analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.state import AnalysisState, Observation, VerificationResult


@dataclass
class RevisionDecision:
    should_retry: bool
    strategy: str
    reason: str


class Reviser:
    def __init__(self, max_revisions: int = 2) -> None:
        self.max_revisions = max_revisions

    def decide(
        self, state: AnalysisState, observation: Observation | None, verification: VerificationResult
    ) -> RevisionDecision:
        if state.revision_count >= self.max_revisions:
            return RevisionDecision(
                should_retry=False,
                strategy="give_up",
                reason=f"reached max_revisions ({self.max_revisions})",
            )

        strategy = self._strategy_for(observation, verification)
        return RevisionDecision(should_retry=True, strategy=strategy, reason=verification.reason)

    # Strategy label per failing verification method. The label is recorded in
    # the trajectory and shown to the selector; the next tool is still chosen
    # by the selector, not here.
    _STRATEGY_BY_METHOD = {
        "execution_status": "retry_with_corrected_arguments",
        "recomputation": "try_alternate_tool_or_recompute",
        "numeric_constraint": "revisit_assumption",
        "suspicious_output": "recompute_with_data_cleaning",
        "duplicate_sensitivity": "recompute_with_data_cleaning",
        "answer_support": "gather_supporting_evidence",
        "answer_grounding": "recompute_unsupported_values",
    }

    @classmethod
    def _strategy_for(cls, observation: Observation | None, verification: VerificationResult) -> str:
        return cls._STRATEGY_BY_METHOD.get(verification.method, "retry")
