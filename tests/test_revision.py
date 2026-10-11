from __future__ import annotations

from agent.revision import Reviser
from agent.state import AnalysisState, VerificationResult
from tools.base import ToolResult, ToolStatus


def _observation(state: AnalysisState):
    state.next_step()
    result = ToolResult(tool_name="dummy", status=ToolStatus.ERROR, summary="failed", error="boom")
    return state.record_observation("dummy", {}, result)


def test_reviser_allows_retry_below_max_revisions(sample_state: AnalysisState):
    obs = _observation(sample_state)
    verification = VerificationResult(passed=False, reason="boom", method="execution_status")
    reviser = Reviser(max_revisions=2)

    decision = reviser.decide(sample_state, obs, verification)

    assert decision.should_retry is True
    assert decision.strategy == "retry_with_corrected_arguments"


def test_reviser_gives_up_at_max_revisions(sample_state: AnalysisState):
    obs = _observation(sample_state)
    verification = VerificationResult(passed=False, reason="boom", method="execution_status")
    reviser = Reviser(max_tool_error_retries=1)

    # A tool error draws on the tool-error budget, so that is the one to use up.
    sample_state.record_revision(trigger_reason="first failure", action="retry", should_retry=True, budget="tool_error")
    decision = reviser.decide(sample_state, obs, verification)

    assert decision.should_retry is False
    assert decision.strategy == "give_up"


def test_reviser_strategy_depends_on_verification_method(sample_state: AnalysisState):
    obs = _observation(sample_state)
    reviser = Reviser(max_revisions=5)

    recompute_fail = VerificationResult(passed=False, reason="mismatch", method="recomputation")
    assert reviser.decide(sample_state, obs, recompute_fail).strategy == "try_alternate_tool_or_recompute"

    constraint_fail = VerificationResult(passed=False, reason="out of range", method="numeric_constraint")
    assert reviser.decide(sample_state, obs, constraint_fail).strategy == "revisit_assumption"
