import json
from types import SimpleNamespace

import pytest

from agent.core import Agent, AgentConfig
from agent.llm import GeminiReviewerLLM, MockLLM, build_reviewer_from_env
from tests.test_verification_tool import _rentals, _call, _answer, MEAN_CODE
from tools.registry import ToolRegistry


def test_independent_reviewer_uses_own_context_and_cost():
    analyst = MockLLM([
        _call("data_inspection", aspect="quality"),
        _call("python_analysis", code=MEAN_CODE),
        _call("verification", mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt"),
        _answer("FINAL_ANSWER: 99999", [2]),
        _answer("FINAL_ANSWER: 10.0", [3]),
    ])
    reviewer = MockLLM([json.dumps({"choice": "B", "reason": "exclude invalid count"})])
    config = AgentConfig(task_understanding_enabled=False, verification_tool_enabled=True,
                         answer_review_enabled=True, candidate_review_enabled=True,
                         answer_checks_blocking=False, disabled_verification_checks=["duplicate_sensitivity"])
    state = Agent(analyst, tools=ToolRegistry(), config=config, reviewer_llm=reviewer).run(
        "Mean cnt on working days?", _rentals())
    assert len(reviewer.calls) == 1
    assert state.final_answer.endswith("10.0")
    assert state.candidate_review["usage"]["calls"] == 1
    assert state.llm_usage["calls"] == len(analyst.calls) + len(reviewer.calls)
    assert "RESULT A" in reviewer.calls[0][1]


def test_gemini_factory_requires_own_key(monkeypatch):
    monkeypatch.setenv("REVIEWER_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "analyst-key-must-not-be-used")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_reviewer_from_env(MockLLM(["x"]))


def test_gemini_transport_is_separate_and_bounded(monkeypatch):
    import openai
    captured = {}

    def create(**kwargs):
        captured["request"] = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"choice":"B"}'))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))

    def client(**kwargs):
        captured["client"] = kwargs
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(openai, "OpenAI", client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    llm = GeminiReviewerLLM()
    assert llm.complete_json("JSON reviewer", "two candidates")["choice"] == "B"
    assert captured["client"]["api_key"] == "test-gemini-key"
    assert captured["client"]["base_url"].startswith("https://generativelanguage.googleapis.com/")
    assert captured["request"]["max_tokens"] == 4096
    assert captured["request"]["model"] == "test-model"
    assert llm.usage.prompt_tokens == 100


def test_gemini_proxy_uses_explicit_endpoint_without_changing_analyst(monkeypatch):
    import openai
    captured = {}
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setenv("GEMINI_API_KEY", "proxy-key")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    GeminiReviewerLLM()
    assert captured["base_url"] == "https://gateway.example/v1"
    assert captured["api_key"] == "proxy-key"


def test_relay_uses_plain_chat_options(monkeypatch):
    import openai
    from agent.llm import RelayReviewerLLM
    request = {}
    def create(**kwargs):
        request.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"choice":"A"}'))])
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setenv("REVIEWER_API_KEY", "test-key")
    monkeypatch.setenv("REVIEWER_MODEL", "qwen-flash")
    monkeypatch.setenv("REVIEWER_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("REVIEWER_TRANSPORT", "sdk")
    assert RelayReviewerLLM().complete_json("JSON only", "choose")["choice"] == "A"
    assert request["model"] == "qwen-flash"
    assert "reasoning_effort" not in request and "response_format" not in request
    assert request["max_tokens"] == 4096


def test_curl_relay_keeps_credentials_off_command_line_and_counts_usage(monkeypatch):
    import subprocess
    from agent.llm import RelayReviewerLLM
    monkeypatch.setenv("REVIEWER_API_KEY", "test-secret")
    monkeypatch.setenv("REVIEWER_MODEL", "qwen-flash")
    monkeypatch.setenv("REVIEWER_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("REVIEWER_TRANSPORT", "curl")
    def run(args, **kwargs):
        assert "test-secret" not in str(args)
        assert "Authorization: Bearer test-secret" in kwargs["input"]
        body = json.dumps({"choices": [{"message": {"content": '{"choice":"B"}'}}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        return SimpleNamespace(returncode=0, stdout=body+'\n200')
    monkeypatch.setattr(subprocess, "run", run)
    llm = RelayReviewerLLM()
    assert llm.complete_json("Return JSON", "choose")["choice"] == "B"
    assert llm.usage.prompt_tokens == 10 and llm.usage.completion_tokens == 5


def test_summary_includes_independent_reviewer_without_counting_shared_client_twice(monkeypatch, tmp_path):
    from scripts import run_eval
    monkeypatch.setattr(run_eval, "summarize_by", lambda *args, **kwargs: {})
    monkeypatch.setattr(run_eval, "paired_comparisons", lambda *args: {})
    usage = {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "latency_ms": 12}
    records = [SimpleNamespace(trajectory={"candidate_review": {"independent_client": separate, "usage": usage}})
               for separate in [True, False]]
    result = run_eval.write_summary(tmp_path, records, dict(usage))
    assert result["llm_usage_total"]["prompt_tokens"] == 200
    assert result["independent_reviewer_usage"]["calls"] == 1
