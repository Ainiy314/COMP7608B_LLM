from __future__ import annotations

from agent.answer_checks import AnswerProvenanceCheck, AnalysisSupportCheck, NumericGroundingCheck
from agent.executor import ToolExecutor
from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.registry import ToolRegistry


def _run(state: AnalysisState, tool: str, arguments: dict):
    state.next_step()
    return ToolExecutor(ToolRegistry()).execute(state, tool, arguments)


def test_grounding_passes_when_numbers_come_from_tool_output(sample_state: AnalysisState):
    _run(sample_state, "python_analysis", {"code": "result = df['sales'].sum()"})  # 2054.2
    result = NumericGroundingCheck().check(sample_state, "Total sales are 2,054.2 across all cities.")
    assert result.passed
    assert result.confidence == 1.0


def test_grounding_accepts_rounded_numbers(sample_state: AnalysisState):
    _run(sample_state, "python_analysis", {"code": "result = df['sales'].sum()"})
    assert NumericGroundingCheck().check(sample_state, "Total sales are about 2054.").passed


def test_grounding_fails_on_number_no_tool_produced(sample_state: AnalysisState):
    _run(sample_state, "python_analysis", {"code": "result = df['sales'].sum()"})
    result = NumericGroundingCheck().check(sample_state, "Total sales are 9,999.")
    assert not result.passed
    assert result.method == "answer_grounding"
    assert result.evidence["unsupported_numbers"] == ["9,999"]
    assert result.confidence == 0.0


def test_grounding_ignores_small_integers_and_conventional_thresholds(sample_state: AnalysisState):
    _run(sample_state, "data_inspection", {"aspect": "overview"})
    answer = "The top 3 cities differ at the 95% confidence level (p < 0.05)."
    assert NumericGroundingCheck().check(sample_state, answer).passed


def test_grounding_counts_numbers_from_the_task_as_supported(sample_state: AnalysisState):
    sample_state.task = "Which cities have sales above 200?"
    _run(sample_state, "data_inspection", {"aspect": "overview"})
    assert NumericGroundingCheck().check(sample_state, "Cities with sales above 200: Chicago.").passed


def test_support_fails_without_any_tool_analysis(sample_state: AnalysisState):
    result = AnalysisSupportCheck().check(sample_state, "There are lots of rows.")
    assert not result.passed
    assert result.method == "answer_support"


def test_support_fails_on_empty_answer(sample_state: AnalysisState):
    _run(sample_state, "data_inspection", {"aspect": "overview"})
    assert not AnalysisSupportCheck().check(sample_state, "   ").passed


def test_support_fails_when_latest_step_failed_verification_and_was_not_redone(sample_state: AnalysisState):
    _run(sample_state, "data_inspection", {"aspect": "overview"})
    _run(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    sample_state.record_verification(passed=False, reason="tool execution failed", method="execution_status")
    # Since stage 2 this is the provenance check's question, and it is asked about the step
    # the answer names as its source -- not about whichever step happens to be the latest.
    result = AnswerProvenanceCheck().check(sample_state, "The answer is fine.", source_steps=[2])
    assert result.outcome == "failure"
    assert "raised an error" in result.reason
    assert AnalysisSupportCheck().check(sample_state, "The answer is fine.").passed  # some tool did run


def test_support_passes_once_the_failed_step_is_redone(sample_state: AnalysisState):
    _run(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    sample_state.record_verification(passed=False, reason="tool execution failed", method="execution_status")
    _run(sample_state, "python_analysis", {"code": "result = df['sales'].sum()"})
    sample_state.record_verification(passed=True, reason="ok", method="execution_status")
    assert AnalysisSupportCheck().check(sample_state, "Total sales were 2054.2.").passed
    # The redone step is the source; the earlier failed attempt is not part of its chain.
    result = AnswerProvenanceCheck().check(sample_state, "Total sales were 2054.2.", source_steps=[2])
    assert result.outcome == "pass" and result.evidence["provenance"]["source_chain"] == [2]


def test_verify_final_combines_checks_and_reports_first_failure(sample_state: AnalysisState):
    verification = Verifier().verify_final(sample_state, "Total sales are 9,999.")
    assert not verification.passed
    assert verification.method == "answer_support"  # no tool ran at all


def test_verify_final_respects_disabled_checks(sample_state: AnalysisState):
    verifier = Verifier(disabled={"answer_support", "answer_provenance", "answer_grounding"})
    verification = verifier.verify_final(sample_state, "Total sales are 9,999.")
    assert verification.passed
    assert verification.method == "none"

    # With only the provenance check left, an answer that names no source is not a pass.
    only_provenance = Verifier(disabled={"answer_support", "answer_grounding"}).verify_final(sample_state, "Total sales are 9,999.")
    assert (only_provenance.outcome, only_provenance.passed, only_provenance.method) == ("unable_to_check", False, "answer_provenance")
