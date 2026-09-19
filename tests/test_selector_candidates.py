"""Dynamic selection: structured candidate evaluation, state-dependent prompts,
and guardrails that validate (never make) the model's choice."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.selector import ToolSelector
from agent.state import AnalysisState
from agent.state_update import update_after_observation
from agent.verifier import Verifier
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT

TOOLS = ["data_inspection", "python_analysis", "statistical_analysis", "visualization"]


def _selector(*responses: str) -> tuple[ToolSelector, MockLLM]:
    llm = MockLLM(list(responses))
    return ToolSelector(llm, ToolRegistry()), llm


def _decision(**fields) -> str:
    base = {"action": "call_tool", "selected_tool": "data_inspection", "arguments": {}, "reason": "look"}
    base.update(fields)
    return json.dumps(base)


def _candidates(scores: dict[str, float], **extra) -> list[dict]:
    return [
        {"tool": tool, "relevance": rel, "expected_reliability": 0.5, "estimated_cost": 0.5, "rationale": f"about {tool}", **extra}
        for tool, rel in scores.items()
    ]


def _act(state: AnalysisState, tool: str, arguments: dict):
    state.next_step()
    return ToolExecutor(ToolRegistry()).execute(state, tool, arguments)


# ---- structured output ---------------------------------------------------------------


def test_decision_carries_the_full_candidate_evaluation(sample_state: AnalysisState):
    selector, _ = _selector(
        _decision(
            interpretation="nothing observed yet",
            next_objective="see what the data looks like",
            candidates=_candidates({"data_inspection": 0.95, "python_analysis": 0.4, "statistical_analysis": 0.2, "visualization": 0.1}),
            confidence=0.8,
            data_quality_findings=["sales looks skewed"],
        )
    )
    decision = selector.select(sample_state)

    assert decision.selected_tool == "data_inspection"
    assert [c["tool"] for c in decision.candidates] == TOOLS
    assert decision.relevance == 0.95  # taken from the chosen candidate's evaluation
    assert decision.expected_reliability == 0.5 and decision.estimated_cost == 0.5
    assert decision.confidence == 0.8
    assert decision.next_objective == "see what the data looks like"
    assert decision.interpretation == "nothing observed yet"
    assert decision.findings == ["sales looks skewed"]
    assert decision.candidates[0]["rationale"] == "about data_inspection"


def test_candidates_carry_static_priors_next_to_the_models_judgement(sample_state: AnalysisState):
    selector, _ = _selector(_decision(candidates=_candidates({"python_analysis": 0.3})))
    [candidate] = selector.select(sample_state).candidates

    spec = ToolRegistry().get("python_analysis").spec()
    assert candidate["expected_reliability"] == 0.5  # the model's own estimate
    assert candidate["prior_expected_reliability"] == spec.expected_reliability  # the static prior
    assert candidate["prior_estimated_cost"] == spec.estimated_cost
    assert "aggregation" in candidate["capabilities"]


def test_candidate_scores_are_clamped_and_bad_entries_dropped(sample_state: AnalysisState):
    raw_candidates = [
        {"tool": "python_analysis", "relevance": 7, "expected_reliability": -2, "estimated_cost": "cheap"},
        {"tool": "made_up_tool", "relevance": 1},
        {"tool": "python_analysis", "relevance": 0.1},  # duplicate entry
        "not a dict",
    ]
    selector, _ = _selector(_decision(candidates=raw_candidates))
    [candidate] = selector.select(sample_state).candidates
    assert (candidate["relevance"], candidate["expected_reliability"], candidate["estimated_cost"]) == (1.0, 0.0, None)


def test_top_level_scores_still_work_without_candidates(sample_state: AnalysisState):
    selector, _ = _selector(_decision(tool="data_inspection", relevance=0.9, expected_reliability=0.98, estimated_cost=0.1, confidence=0.8))
    decision = selector.select(sample_state)
    assert decision.candidates == []
    assert (decision.relevance, decision.expected_reliability, decision.estimated_cost) == (0.9, 0.98, 0.1)


def test_the_models_choice_is_honoured_even_against_its_own_scores_and_the_priors(sample_state: AnalysisState):
    """Nothing in code ranks tools: the model rated data_inspection highest and
    it has the best prior, yet it chose visualization -- that is what runs."""
    responses = _decision(
        selected_tool="visualization",
        arguments={"kind": "histogram", "x": "sales"},
        candidates=_candidates({"data_inspection": 0.99, "visualization": 0.2}),
    )
    decision = _selector(responses)[0].select(sample_state)
    prior = {t.name: t.expected_reliability for t in ToolRegistry().specs()}
    assert prior["data_inspection"] > prior["visualization"]
    assert decision.selected_tool == "visualization"


def test_final_answer_decision_keeps_the_models_interpretation(sample_state: AnalysisState):
    selector, _ = _selector(json.dumps({"action": "final_answer", "final_answer": "42", "reason": "done", "interpretation": "the sum is 42"}))
    decision = selector.select(sample_state)
    assert (decision.action, decision.final_answer, decision.interpretation) == ("final_answer", "42", "the sum is 42")


# ---- the prompt is built from the evolving state ------------------------------------------


def test_prompt_contains_everything_the_decision_depends_on():
    dirty = pd.read_csv(REPO_ROOT / "data" / "dirty_sales.csv")
    state = AnalysisState(task="What is the West total?", dataframe=dirty, dataset_info={"n_rows": 235})
    state.current_objective = "total the West region's sales"
    state.set_subtask("look at the data first")
    update_after_observation(state, _act(state, "data_inspection", {"aspect": "overview"}))
    state.annotate_last_action("duplicates and a text sales column")
    obs = _act(state, "python_analysis", {"code": "result = float(pd.to_numeric(df['sales'], errors='coerce').sum())"})
    check = Verifier().verify(state, obs)
    state.record_verification(check.passed, check.reason, check.method)

    prompt = ToolSelector(MockLLM(["{}"]), ToolRegistry()).build_prompt(state)

    assert "ORIGINAL TASK: What is the West total?" in prompt  # original task
    assert "OBJECTIVE: total the West region's sales" in prompt  # current objective
    assert "CURRENT SUBTASK: look at the data first" in prompt
    assert "12 rows are exact duplicates" in prompt  # data-quality finding
    assert "[step 1] data_inspection(aspect='overview')" in prompt  # previous actions with arguments
    assert "exact duplicate rows: 12" in prompt  # previous observation (the result itself)
    assert "scalar = " in prompt  # ... and the python result
    assert "FAILED OR REJECTED ATTEMPTS" in prompt and "verification failed because" in prompt  # previous failures
    assert "VERIFICATION STATUS: last step check=FAIL" in prompt  # verification status
    for tool in TOOLS:  # all candidate tools with capabilities and priors
        assert f'"name": "{tool}"' in prompt
    assert "outlier_detection" in prompt and "hypothesis_testing" in prompt
    assert "prior_expected_reliability" in prompt and "prior_estimated_cost" in prompt


def test_the_second_decision_prompt_differs_because_the_state_changed(sample_state: AnalysisState):
    selector, llm = _selector(_decision(), _decision())
    selector.select(sample_state)
    _act(sample_state, "python_analysis", {"code": "result = round(df['sales'].sum(), 2)"})
    selector.select(sample_state)

    first, second = (user for _, user in llm.calls)
    assert "COMPLETED ACTIONS: none yet" in first and "2054.2" not in first
    assert "COMPLETED ACTIONS (1)" in second and "scalar = 2054.2" in second


# ---- guardrails validate, never choose --------------------------------------------------------


def test_repeating_a_failed_action_unchanged_is_rejected_and_reprompted(sample_state: AnalysisState):
    failing = {"code": "result = 1 / 0"}
    _act(sample_state, "python_analysis", failing)
    selector, llm = _selector(
        _decision(selected_tool="python_analysis", arguments=failing),  # identical: rejected
        _decision(selected_tool="python_analysis", arguments={"code": "result = 1"}),  # changed: accepted
    )
    decision = selector.select(sample_state)

    assert decision.arguments == {"code": "result = 1"}
    assert len(llm.calls) == 2
    assert "already failed" in llm.calls[1][1]


def test_switching_tool_after_a_failure_is_allowed(sample_state: AnalysisState):
    _act(sample_state, "python_analysis", {"code": "result = 1 / 0"})
    selector, _ = _selector(_decision(selected_tool="data_inspection", arguments={"aspect": "overview"}))
    assert selector.select(sample_state).selected_tool == "data_inspection"


def test_a_retry_is_allowed_once_something_has_succeeded_since(sample_state: AnalysisState):
    """Data may have changed in between, so the same call is a new attempt."""
    failing = {"test": "describe_ci", "columns": ["nope"]}
    _act(sample_state, "statistical_analysis", failing)
    _act(sample_state, "data_inspection", {"aspect": "schema"})
    selector, _ = _selector(_decision(selected_tool="statistical_analysis", arguments=failing))
    assert selector.select(sample_state).selected_tool == "statistical_analysis"


def test_repeating_an_action_that_failed_verification_is_rejected(sample_state: AnalysisState):
    same = {"code": "result = None"}
    obs = _act(sample_state, "python_analysis", same)
    check = Verifier().verify(sample_state, obs)
    sample_state.record_verification(check.passed, check.reason, check.method)
    selector, llm = _selector(
        _decision(selected_tool="python_analysis", arguments=same),
        _decision(selected_tool="python_analysis", arguments={"code": "result = 3"}),
    )
    assert selector.select(sample_state).arguments == {"code": "result = 3"}
    assert len(llm.calls) == 2


def test_persistent_repetition_falls_back_safely(sample_state: AnalysisState):
    failing = {"code": "result = 1 / 0"}
    _act(sample_state, "python_analysis", failing)
    selector, _ = _selector(_decision(selected_tool="python_analysis", arguments=failing))
    decision = selector.select(sample_state)
    assert decision.selected_tool == "data_inspection" and "guardrail fallback" in decision.reason


@pytest.mark.parametrize(
    "raw",
    [
        {"action": "call_tool", "selected_tool": "pandas_groupby", "arguments": {}},
        {"action": "call_tool", "selected_tool": "python_analysis", "arguments": {}},  # missing required 'code'
        {"action": "call_tool", "selected_tool": "data_inspection", "arguments": "aspect=overview"},
        {"action": "sleep"},
    ],
)
def test_invalid_selections_never_reach_execution(sample_state: AnalysisState, raw: dict):
    decision = _selector(json.dumps(raw))[0].select(sample_state)
    assert decision.selected_tool == "data_inspection" and "guardrail fallback" in decision.reason
