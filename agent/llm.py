"""LLM abstraction (CLAUDE.md section 11).

All LLM access goes through :class:`LLMInterface` so the agent core never
depends on a specific provider or SDK, no API key is hard-coded, and the
provider can be swapped (or replaced with a scripted mock for tests)
without touching agent logic.
"""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMUsage:
    """Cumulative LLM cost counters (CLAUDE.md section 14 efficiency:
    token usage, latency). Token counts stay 0 when the provider does not
    report them (e.g. ``MockLLM``)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    def record(self, latency_ms: float, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        self.calls += 1
        self.latency_ms += latency_ms
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    def snapshot(self) -> "LLMUsage":
        return LLMUsage(self.calls, self.prompt_tokens, self.completion_tokens, self.latency_ms)

    def delta(self, since: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            self.calls - since.calls,
            self.prompt_tokens - since.prompt_tokens,
            self.completion_tokens - since.completion_tokens,
            self.latency_ms - since.latency_ms,
        )

    def to_dict(self) -> dict:
        return asdict(self)


class LLMInterface(ABC):
    """Minimal chat-completion contract the agent core relies on."""

    @property
    def usage(self) -> LLMUsage:
        """Cumulative usage of this instance. Created lazily so LLM
        implementations (including test doubles) need no ``super().__init__``;
        implementations record into it from ``complete``."""
        if "_usage" not in self.__dict__:
            self.__dict__["_usage"] = LLMUsage()
        return self.__dict__["_usage"]

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Return the model's raw text completion for one turn."""

    def complete_json(self, system: str, user: str) -> dict:
        """Call ``complete`` and parse a JSON object out of the response.

        Tolerant of responses wrapped in markdown code fences, since not
        every provider/model reliably emits bare JSON.
        """
        raw = self.complete(system, user)
        return _extract_json(raw)


def _extract_json(raw: str) -> dict:
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        # Fall back to the first {...} block in the text.
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            return json.loads(brace_match.group(0))
        raise ValueError(f"LLM response was not valid JSON: {raw!r}") from exc


class OpenAICompatibleLLM(LLMInterface):
    """Talks to any OpenAI-compatible chat completions endpoint.

    Configuration is read from environment variables so no key ever lives
    in source code:

    * ``LLM_API_KEY``  -- required.
    * ``LLM_MODEL``    -- defaults to ``gpt-4o-mini``.
    * ``LLM_BASE_URL`` -- optional, for Azure/self-hosted/local providers.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        api_key = api_key or os.environ.get("LLM_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key found. Set LLM_API_KEY (see .env.example) or pass api_key explicitly."
            )
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.temperature = temperature

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "The 'openai' package is required for OpenAICompatibleLLM. "
                "Install it with `pip install openai`."
            ) from exc

        base_url = base_url or os.environ.get("LLM_BASE_URL") or None
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={"api-key": api_key},
        )

    def complete(self, system: str, user: str) -> str:
        started = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        provider_usage = getattr(response, "usage", None)
        self.usage.record(
            latency_ms=(time.perf_counter() - started) * 1000,
            prompt_tokens=getattr(provider_usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(provider_usage, "completion_tokens", 0) or 0,
        )
        return response.choices[0].message.content or ""


class DeepSeekLLM(OpenAICompatibleLLM):
    """DeepSeek chat models via their OpenAI-compatible API.

    DeepSeek is the default provider for this project. Configuration is
    read from environment variables, never hard-coded:

    * ``DEEPSEEK_API_KEY``  -- required.
    * ``DEEPSEEK_MODEL``    -- defaults to ``deepseek-chat``.
    * ``DEEPSEEK_BASE_URL`` -- defaults to ``https://api.deepseek.com``.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError(
                "No DeepSeek API key found. Set DEEPSEEK_API_KEY (see .env.example) "
                "or pass api_key explicitly."
            )
        model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        super().__init__(model=model, api_key=api_key, base_url=base_url, temperature=temperature)


class MockLLM(LLMInterface):
    """Deterministic, scripted LLM for tests and offline development.

    Responses are consumed in order; if the queue is exhausted the last
    response is repeated. This makes agent-loop tests fully deterministic
    and network-free.
    """

    def __init__(self, responses: list[str]) -> None:
        if not responses:
            raise ValueError("MockLLM requires at least one scripted response")
        self._responses = list(responses)
        self._index = 0
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        self.usage.record(latency_ms=0.0)
        response = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return response


#: Generic demo script used when LLM_PROVIDER=mock: task understanding, then
#: inspect the dataset once, then give a canned final answer. Not task-aware -- only meant to exercise
#: the full pipeline (API, events, UI) without a real API key.
_DEMO_MOCK_RESPONSES = [
    json.dumps(
        {
            "objective": "Demo mode: inspect the dataset (no real task understanding without an LLM provider).",
            "expected_output": "a short description of the dataset",
            "candidate_operations": ["data inspection"],
            "ambiguities": [],
        }
    ),
    json.dumps(
        {
            "action": "call_tool",
            "tool": "data_inspection",
            "arguments": {"aspect": "overview"},
            "reason": "No LLM provider configured (LLM_PROVIDER=mock): inspecting the dataset as a demo step.",
            "relevance": 0.5,
            "expected_reliability": 0.98,
            "estimated_cost": 0.1,
            "confidence": 0.5,
        }
    ),
    json.dumps(
        {
            "action": "final_answer",
            "final_answer": (
                "Running in mock mode (no LLM_PROVIDER=deepseek configured): this is a demo "
                "trajectory showing dataset inspection only. Set DEEPSEEK_API_KEY and "
                "LLM_PROVIDER=deepseek for real task-driven analysis."
            ),
            "reason": "Demo mode has no real reasoning; returning a fixed explanation.",
        }
    ),
]


def build_llm_from_env() -> LLMInterface:
    """Construct the configured :class:`LLMInterface` from environment
    variables. ``LLM_PROVIDER`` selects the provider (default: ``mock``,
    so the system runs out of the box without an API key)."""
    provider = os.environ.get("LLM_PROVIDER", "mock").lower()
    if provider == "deepseek":
        return DeepSeekLLM()
    if provider == "mock":
        return MockLLM(responses=list(_DEMO_MOCK_RESPONSES))
    if provider == "demo":
        from agent.demo_llm import DemoLLM  # imported here: demo_llm imports this module

        return DemoLLM()
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; expected 'deepseek', 'demo' or 'mock'")
