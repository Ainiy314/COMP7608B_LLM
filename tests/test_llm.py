from __future__ import annotations

import pytest

from agent.llm import MockLLM


def test_mock_llm_returns_scripted_responses_in_order():
    llm = MockLLM(responses=["first", "second"])
    assert llm.complete("sys", "u1") == "first"
    assert llm.complete("sys", "u2") == "second"


def test_mock_llm_repeats_last_response_when_exhausted():
    llm = MockLLM(responses=["only"])
    assert llm.complete("sys", "u1") == "only"
    assert llm.complete("sys", "u2") == "only"


def test_mock_llm_records_calls():
    llm = MockLLM(responses=["r"])
    llm.complete("sys", "user message")
    assert llm.calls == [("sys", "user message")]


def test_complete_json_parses_bare_json():
    llm = MockLLM(responses=['{"action": "final_answer", "final_answer": "42"}'])
    parsed = llm.complete_json("sys", "u")
    assert parsed == {"action": "final_answer", "final_answer": "42"}


def test_complete_json_parses_fenced_json():
    llm = MockLLM(responses=['Here you go:\n```json\n{"a": 1}\n```'])
    assert llm.complete_json("sys", "u") == {"a": 1}


def test_complete_json_raises_on_garbage():
    llm = MockLLM(responses=["not json at all"])
    with pytest.raises(ValueError):
        llm.complete_json("sys", "u")
