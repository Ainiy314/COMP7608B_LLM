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

from agent.state import (
    BUDGET_CHECK,
    BUDGET_TOOL_ERROR,
    OUTCOME_UNSTABLE,
    TRIGGER_CHECK_FAILURE,
    TRIGGER_CHECK_UNSTABLE,
    TRIGGER_TOOL_ERROR,
    AnalysisState,
    Observation,
    VerificationResult,
)


@dataclass
class RevisionDecision:
    should_retry: bool
    strategy: str
    reason: str
    budget: str = BUDGET_CHECK
    """Which retry budget this draws on: ``tool_error`` or ``check``."""
    trigger: str = TRIGGER_CHECK_FAILURE
    """``tool_error``, ``check_failure`` or ``check_unstable``."""


class Reviser:
    """Two separate budgets (RELIABILITY.md section 11): a tool that raised an
    error may be retried ``max_tool_error_retries`` times, and a check that
    ended in failure or unstable may lead to ``max_revisions`` revisions. A
    syntax error therefore never uses up the retries meant for check results.
    A result that could not be checked starts no revision at all."""

    def __init__(self, max_revisions: int = 2, max_tool_error_retries: int = 2) -> None:
        self.max_revisions = max_revisions
        self.max_tool_error_retries = max_tool_error_retries

    def decide(
        self, state: AnalysisState, observation: Observation | None, verification: VerificationResult
    ) -> RevisionDecision:
        if verification.method == "execution_status":
            budget, trigger = BUDGET_TOOL_ERROR, TRIGGER_TOOL_ERROR
            used, limit, name = state.tool_error_retries, self.max_tool_error_retries, "max_tool_error_retries"
        else:
            budget = BUDGET_CHECK
            trigger = TRIGGER_CHECK_UNSTABLE if verification.outcome == OUTCOME_UNSTABLE else TRIGGER_CHECK_FAILURE
            used, limit, name = state.check_revisions, self.max_revisions, "max_revisions"

        if used >= limit:
            return RevisionDecision(
                should_retry=False, strategy="give_up", reason=f"reached {name} ({limit})", budget=budget, trigger=trigger
            )

        strategy = self._strategy_for(observation, verification)
        return RevisionDecision(
            should_retry=True, strategy=strategy, reason=verification.reason, budget=budget, trigger=trigger
        )

    # Strategy label per failing verification method. The label is recorded in
    # the trajectory and shown to the selector; the next tool is still chosen
    # by the selector, not here.
    _STRATEGY_BY_METHOD = {
        "execution_status": "retry_with_corrected_arguments",
        "recomputation": "try_alternate_tool_or_recompute",
        "numeric_constraint": "revisit_assumption",
        "suspicious_output": "recompute_with_data_cleaning",
        "duplicate_sensitivity": "recompute_with_data_cleaning",
        "cross_check": "resolve_cross_tool_disagreement",
        "answer_support": "gather_supporting_evidence",
        "answer_provenance": "verify_answer_sources",
        "answer_grounding": "recompute_unsupported_values",
        "analysis_declaration": "correct_analysis_declaration",
    }

    @classmethod
    def _strategy_for(cls, observation: Observation | None, verification: VerificationResult) -> str:
        return cls._STRATEGY_BY_METHOD.get(verification.method, "retry")
