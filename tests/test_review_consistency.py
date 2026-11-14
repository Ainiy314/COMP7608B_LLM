import json

from agent.llm import MockLLM
from agent.reviewer import ConsistentCandidateReviewer
from tests.test_verification_tool import _sensitive_state


def reviewer(*choices):
    return ConsistentCandidateReviewer(MockLLM([json.dumps({"choice": c, "reason": "evidence"}) for c in choices]))


def test_same_letter_after_order_swap_is_withheld():
    state, check = _sensitive_state()
    result = reviewer("A", "A").review(state, check)
    assert result["status"] == "inconclusive" and "choice" not in result
    assert result["votes"][0]["mapped_choice"] != result["votes"][1]["mapped_choice"]


def test_same_candidate_identity_in_two_orders_is_accepted():
    state, check = _sensitive_state()
    result = reviewer("B", "A").review(state, check)
    assert result["status"] == "ok" and result["choice"] == "alternative"


def test_uncertain_and_invalid_strings_never_force_a_choice():
    state, check = _sensitive_state()
    for choice in ["uncertain", "BOTH", "BAD", ""]:
        r = reviewer(choice)
        assert r.review(state, check)["status"] == "inconclusive"
        assert len(r.llm.calls) == 1


def test_oversized_candidate_is_not_silently_truncated():
    state, check = _sensitive_state()
    check.data["original"] = "x"*6001
    r = reviewer("A")
    assert r.review(state, check)["status"] == "inconclusive"
    assert not r.llm.calls


def test_malformed_review_is_inconclusive_and_does_not_escape():
    state, check = _sensitive_state()
    r = ConsistentCandidateReviewer(MockLLM(["not JSON"]))
    assert r.review(state, check)["status"] == "inconclusive"


def test_inconsistent_advice_is_not_forwarded_to_the_analyst():
    from agent.core import Agent, AgentConfig
    from tests.test_verification_tool import _rentals, _call, _answer, MEAN_CODE
    from tools.registry import ToolRegistry
    data = _rentals()
    value = float(data.loc[data.workingday == 1, "cnt"].mean())
    analyst = MockLLM([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer(f"FINAL_ANSWER: {value}", [2]),
    ])
    critic = MockLLM([json.dumps({"choice": "A", "reason": "unsafe advice"})]*2)
    config = AgentConfig(task_understanding_enabled=False, verification_tool_enabled=True,
        candidate_review_enabled=True, candidate_review_consistency_check=True,
        answer_checks_blocking=False, disabled_verification_checks=["duplicate_sensitivity"])
    result = Agent(analyst, tools=ToolRegistry(), config=config, reviewer_llm=critic).run("Mean cnt?", data)
    assert result.candidate_review["status"] == "inconclusive"
    assert len(critic.calls) == 2
    assert "unsafe advice" not in analyst.calls[-1][1]
    assert result.llm_usage["calls"] == len(analyst.calls)+2
