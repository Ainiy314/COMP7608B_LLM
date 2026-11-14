"""Dynamic tool selection (CLAUDE.md section 7) -- research-critical.

``ToolSelector`` asks the LLM to decide the next action from the *current
analysis state* (the task and objective, every completed action with what it
actually returned, the data-quality findings, failed attempts, and the
verification status -- see ``agent/state_view.py``) and the four semantic
tools' cards. The model must:

* interpret the latest result;
* evaluate **every** candidate tool (relevance, expected reliability,
  estimated cost, rationale) for the next step;
* select one tool with its arguments, or give the final answer.

The static cost/reliability numbers on the tool cards are *priors shown to
the model*; nothing in code scores tools or picks one -- the choice is the
model's. Code only validates what it returns, deterministically:

* the selected tool must exist in the registry;
* its required arguments must be present;
* an action that already failed (errored or failed verification) must not be
  repeated unchanged while nothing has succeeded since;
* malformed output triggers a bounded number of re-prompts, then a safe
  fallback -- the agent must never crash on bad LLM output.

``FixedSequenceSelector`` implements the same interface but replays a
fixed tool order, so it can stand in for ``ToolSelector`` to realize
CLAUDE.md section 13's Baseline 2 (fixed tool-use agent) and the section 15
ablation, without ``core.py`` branching on selection strategy at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agent.llm import LLMInterface
from agent.declaration import normalize_declaration
from agent.provenance import normalize_declared_steps
from agent.coverage import data_handling_from_text, normalize_data_handling
from agent.state import AnalysisState
from tools.registry import ToolRegistry

Action = Literal["call_tool", "final_answer"]

_FALLBACK_TOOL = "data_inspection"

_SELECTION_SYSTEM_PROMPT = """You are the tool-selection component of a data-analysis agent.
At each step you decide the single next action from the CURRENT ANALYSIS STATE.

How to decide:
- Read the whole state: the original task and objective, every completed action and what it
  actually returned, the data-quality findings, the failed attempts, and the verification status.
- Interpret the latest result: what does it tell you, and does it change what should happen next?
- Evaluate EVERY available tool for the next step: relevance to the task now, expected reliability,
  and estimated cost, each in [0, 1]. The priors on the tool cards are only priors; judge from the state.
- Select the tool that best advances the task given what has been observed so far.
- Do not repeat an action that already failed or was rejected unless you change the tool or its
  arguments. If a verification failed, use its stated reason to change your approach.
- If a data-quality finding affects the result the task asks for, handle it the way the task specifies.
- When the observations already contain what is needed, give the final answer, quoting numbers
  exactly as they appear in the results, and list in "source_steps" the step numbers whose results
  the answer states. Only what a step returned counts as a source: not the code you wrote, not the task text.
  Include sources for contextual numbers too (sample sizes, row counts, medians and ranges).
  If you want to state a derived number such as a difference or percentage, first call a tool that
  returns that number explicitly. Do not calculate extra numbers while writing the answer.
  If an answer check reports missing sources or unsupported numbers, fix the computation or source
  declaration before resubmitting; keep valid results and do not invent evidence or hide a failed check.
  End the final_answer text with one line "FINAL_ANSWER: <value>" holding only what the task asks for.
  Also describe in "analysis" how the answer was computed in those steps.

Respond with ONLY a JSON object, no prose. To take an action:
{"interpretation": "<what the latest result tells you; empty on the first step>",
 "next_objective": "<what the next action should achieve>",
 "candidates": [{"tool": "<tool name>", "relevance": 0.0, "expected_reliability": 0.0,
                 "estimated_cost": 0.0, "rationale": "<why / why not now>"}, ... one entry per available tool],
 "action": "call_tool", "selected_tool": "<tool name>", "arguments": {...}, "confidence": 0.0,
 "reason": "<why this tool now>",
 "data_quality_findings": ["<optional: facts you established that are not already listed>"]}
When you can answer the task:
{"interpretation": "<...>", "action": "final_answer", "final_answer": "<answer text>",
 "source_steps": [<step numbers whose results the answer states>],
 "analysis": {"measure_columns": ["<columns that were computed on>"],
              "aggregation": "<sum | mean | count | count_distinct | ratio | other>",
              "group_by": ["<grouping columns, or empty>"],
              "filters": [{"column": "<column>", "condition": "<condition applied>"}],
              "count_unit": "<rows, or the column whose distinct values were counted>",
              "method": "<the statistical test used, by its tool name, or empty>"},
 "reason": "<why you can answer now>"}
"""

# Round-5 ablation (docs/evaluation/ROUND5_PREREG.md): this instruction is in every round's prompt;
# with AgentConfig.data_handling_instruction=False it is removed, and nothing replaces it.
DATA_HANDLING_INSTRUCTION = '- If a data-quality finding affects the result the task asks for, handle it the way the task specifies.\n'
assert DATA_HANDLING_INSTRUCTION in _SELECTION_SYSTEM_PROMPT
_SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING = _SELECTION_SYSTEM_PROMPT.replace(DATA_HANDLING_INSTRUCTION, "")

_ARGUMENTS_SYSTEM_PROMPT = """You fill in the arguments of a tool call for a data-analysis agent.
The tool has ALREADY been chosen by a fixed policy: do not choose another tool and do not answer the task.
Given the task, the current state, and the tool's input schema, respond with ONLY a JSON object:
{"arguments": {...}}
"""


class SelectorError(Exception):
    """Raised internally when an LLM decision fails guardrail validation."""


@dataclass
class SelectorDecision:
    """Structured tool-selection (or finalization) decision."""

    action: Action
    selected_tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    relevance: float | None = None
    expected_reliability: float | None = None
    estimated_cost: float | None = None
    confidence: float | None = None
    final_answer: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    """The model's evaluation of each candidate tool (see ``ToolSelectionRecord``)."""
    interpretation: str = ""
    next_objective: str = ""
    findings: list[str] = field(default_factory=list)
    """Data-quality facts the model reports (recorded with source ``"llm"``)."""
    source_steps: list[int] | None = None
    """With a final answer: the steps the model says the answer rests on.
    ``None`` when it declared none (or the declaration was unusable). A
    statement to be checked by the provenance check, not a fact."""
    analysis: dict[str, Any] | None = None
    """With a final answer: how the model says the answer was computed
    (``agent/declaration.py``). ``None`` when it declared nothing usable.
    Also a statement to be checked, not a fact."""
    data_handling: list[dict[str, str]] | None = None
    """With a final answer: how the model says flagged columns were handled
    (``agent/coverage.py``, A7). Not asked for in the system prompt; the A7
    check asks for it when it rejects an answer. A statement, not a fact."""


class SelectorProtocol(Protocol):
    def select(self, state: AnalysisState) -> SelectorDecision: ...


class ToolSelector:
    """LLM-driven dynamic tool selection with deterministic guardrails."""

    def __init__(
        self, llm: LLMInterface, registry: ToolRegistry, max_attempts: int = 2, data_handling_instruction: bool = True
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.max_attempts = max_attempts
        self.system_prompt = (
            _SELECTION_SYSTEM_PROMPT if data_handling_instruction else _SELECTION_SYSTEM_PROMPT_WITHOUT_DATA_HANDLING
        )

    def select(self, state: AnalysisState) -> SelectorDecision:
        last_error: str | None = None
        for _ in range(self.max_attempts):
            try:
                raw = self._ask_llm(state, error_hint=last_error)
                return self._parse_and_validate(raw, state)
            except SelectorError as exc:
                last_error = str(exc)

        return SelectorDecision(
            action="call_tool",
            selected_tool=_FALLBACK_TOOL,
            arguments={},
            reason=f"guardrail fallback: LLM produced invalid selections after {self.max_attempts} attempts ({last_error})",
        )

    # ---- internals ---------------------------------------------------

    def build_prompt(self, state: AnalysisState, error_hint: str | None = None) -> str:
        """The user prompt for one decision: tool cards + current state."""
        prompt = (
            "AVAILABLE TOOLS (reliability and cost are static priors, not decisions):\n"
            f"{json.dumps(self._tool_cards(), indent=1, default=str)}\n\n"
            f"CURRENT ANALYSIS STATE:\n{state.summary_for_llm()}\n\n"
            "What should happen next?"
        )
        if error_hint:
            prompt += f"\n\nYour previous response was invalid: {error_hint}. Respond again, correctly."
        return prompt

    def _tool_cards(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "capabilities": spec.capabilities,
                "input_schema": spec.input_schema,
                "required_arguments": spec.required_arguments,
                "output": spec.output_description,
                "prior_expected_reliability": spec.expected_reliability,
                "prior_estimated_cost": spec.estimated_cost,
            }
            for spec in self.registry.specs()
        ]

    def _ask_llm(self, state: AnalysisState, error_hint: str | None) -> dict:
        try:
            return self.llm.complete_json(self.system_prompt, self.build_prompt(state, error_hint))
        except ValueError as exc:
            raise SelectorError(f"response was not valid JSON: {exc}") from exc

    def _parse_and_validate(self, raw: dict, state: AnalysisState | None = None) -> SelectorDecision:
        if not isinstance(raw, dict):
            raise SelectorError("response was not a JSON object")

        action = raw.get("action")
        if action not in ("call_tool", "final_answer"):
            raise SelectorError(f"unknown action {action!r}")

        common = {
            "reason": str(raw.get("reason", "")),
            "interpretation": str(raw.get("interpretation") or ""),
        }

        if action == "final_answer":
            final_answer = raw.get("final_answer")
            if not isinstance(final_answer, str) or not final_answer.strip():
                raise SelectorError("final_answer action missing non-empty 'final_answer'")
            return SelectorDecision(
                action="final_answer",
                final_answer=final_answer,
                source_steps=normalize_declared_steps(raw.get("source_steps")),  # lenient: never an error
                analysis=normalize_declaration(raw.get("analysis")),  # lenient as well
                data_handling=(
                    normalize_data_handling(raw.get("data_handling")) or data_handling_from_text(final_answer)
                ),  # lenient as well; a statement put into the answer text also counts
                **common,
            )

        tool_name = raw.get("selected_tool", raw.get("tool"))
        if not isinstance(tool_name, str) or tool_name not in self.registry:
            raise SelectorError(f"selected tool {tool_name!r} does not exist in the registry")

        arguments = raw.get("arguments", {})
        if not isinstance(arguments, dict):
            raise SelectorError("'arguments' must be a JSON object")

        tool = self.registry.get(tool_name)
        missing = [a for a in tool.required_arguments if a not in arguments or arguments[a] in (None, "", [])]
        if missing:
            raise SelectorError(f"missing required arguments {missing} for tool {tool_name!r}")

        if state is not None and _repeats_failed_action(state, tool_name, arguments):
            raise SelectorError(
                f"{tool_name!r} with these arguments already failed and nothing has succeeded since; "
                "change the tool or the arguments"
            )

        candidates = self._normalize_candidates(raw.get("candidates"))
        chosen = next((c for c in candidates if c["tool"] == tool_name), {})

        def score(key: str) -> float | None:
            top_level = _unit_interval(raw.get(key))
            return top_level if top_level is not None else chosen.get(key)

        findings = raw.get("data_quality_findings")
        return SelectorDecision(
            action="call_tool",
            selected_tool=tool_name,
            arguments=arguments,
            relevance=score("relevance"),
            expected_reliability=score("expected_reliability"),
            estimated_cost=score("estimated_cost"),
            confidence=_unit_interval(raw.get("confidence")),
            candidates=candidates,
            next_objective=str(raw.get("next_objective") or ""),
            findings=[str(f) for f in findings if str(f).strip()] if isinstance(findings, list) else [],
            **common,
        )

    def _normalize_candidates(self, raw_candidates: Any) -> list[dict[str, Any]]:
        """The model's per-tool evaluation, cleaned: unknown tools and
        duplicates dropped, scores clamped to [0, 1], and the tool's static
        priors attached so evaluation can later compare judgement to prior."""
        if not isinstance(raw_candidates, list):
            return []
        normalized, seen = [], set()
        for entry in raw_candidates:
            if not isinstance(entry, dict):
                continue
            name = entry.get("tool", entry.get("name"))
            if not isinstance(name, str) or name not in self.registry or name in seen:
                continue
            seen.add(name)
            spec = self.registry.get(name).spec()
            normalized.append(
                {
                    "tool": name,
                    "relevance": _unit_interval(entry.get("relevance")),
                    "expected_reliability": _unit_interval(entry.get("expected_reliability")),
                    "estimated_cost": _unit_interval(entry.get("estimated_cost")),
                    "rationale": str(entry.get("rationale", entry.get("reason", "")) or ""),
                    "prior_expected_reliability": spec.expected_reliability,
                    "prior_estimated_cost": spec.estimated_cost,
                    "capabilities": list(spec.capabilities),
                }
            )
        return normalized


def _repeats_failed_action(state: AnalysisState, tool_name: str, arguments: dict[str, Any]) -> bool:
    """Whether this exact call already failed and no action has succeeded
    since (if something succeeded, the data may have changed, so a retry is
    a genuinely new attempt)."""
    key = _call_key(tool_name, arguments)
    for index in range(len(state.completed_actions) - 1, -1, -1):
        action = state.completed_actions[index]
        if _call_key(action.tool, action.arguments) == key and action.failed:
            return not any(a.status == "success" for a in state.completed_actions[index + 1 :])
    return False


def _call_key(tool_name: str, arguments: dict[str, Any]) -> tuple[str, str]:
    return tool_name, json.dumps(arguments, sort_keys=True, default=str)


def _unit_interval(value: Any) -> float | None:
    number = _as_float(value)
    return None if number is None else min(1.0, max(0.0, number))


class FixedSequenceSelector:
    """Replays a fixed tool order (CLAUDE.md section 13 Baseline 2 /
    section 15 ablation: fixed vs dynamic tool selection).

    The *tool* never adapts to observations. Tools that need arguments
    (e.g. ``python_analysis`` needs ``code``) cannot run without them, so if
    ``llm`` and ``registry`` are given the LLM is asked to fill in *only the
    arguments* of the already-chosen tool. That keeps the comparison with
    dynamic selection about the tool choice, not about who writes the
    arguments. Without ``llm`` the selector makes no LLM call and passes no
    arguments.
    """

    def __init__(
        self,
        tool_sequence: list[str],
        llm: LLMInterface | None = None,
        registry: ToolRegistry | None = None,
        max_attempts: int = 2,
    ) -> None:
        self.tool_sequence = tool_sequence
        self.llm = llm
        self.registry = registry
        self.max_attempts = max_attempts
        self._position = 0

    def select(self, state: AnalysisState) -> SelectorDecision:
        if self._position >= len(self.tool_sequence):
            return SelectorDecision(
                action="final_answer",
                final_answer="",  # core.py fills this in with a best-effort synthesis
                reason="fixed tool sequence exhausted",
            )
        tool_name = self.tool_sequence[self._position]
        self._position += 1
        arguments, reason = self._arguments_for(state, tool_name)
        return SelectorDecision(action="call_tool", selected_tool=tool_name, arguments=arguments, reason=reason)

    def _arguments_for(self, state: AnalysisState, tool_name: str) -> tuple[dict[str, Any], str]:
        reason = "fixed tool-selection policy"
        if self.llm is None or self.registry is None or tool_name not in self.registry:
            return {}, reason
        tool = self.registry.get(tool_name)
        if not tool.required_arguments:
            return {}, reason

        user_prompt = (
            f"Chosen tool: {tool_name}\nTool spec: {tool.spec().to_dict()}\n\n"
            f"Current state:\n{state.summary_for_llm()}\n\nProvide the arguments for this tool call."
        )
        last_error = "no attempt made"
        for _ in range(self.max_attempts):
            try:
                raw = self.llm.complete_json(_ARGUMENTS_SYSTEM_PROMPT, user_prompt)
            except ValueError as exc:
                last_error = f"response was not valid JSON: {exc}"
                continue
            arguments = raw.get("arguments") if isinstance(raw, dict) else None
            if not isinstance(arguments, dict):
                last_error = "response has no 'arguments' object"
                continue
            missing = [a for a in tool.required_arguments if arguments.get(a) in (None, "", [])]
            if missing:
                last_error = f"missing required arguments {missing}"
                continue
            return arguments, f"{reason} (arguments filled by LLM)"
        return {}, f"{reason} (argument filling failed: {last_error}; executing without arguments)"


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
