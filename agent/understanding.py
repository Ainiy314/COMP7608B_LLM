"""Task understanding (CLAUDE.md section 3: Task -> Task Understanding).

One LLM call turns the raw question into an explicit objective, the form the
answer should take, and hints about which kinds of operation may be needed.
The hints are deliberately *not* a plan or tool sequence: which tool runs
next is still decided step by step by the selector from the evolving state
(CLAUDE.md section 7).

If the LLM output is unusable the understander falls back to the raw task
and reports ``fallback=True`` so the run log shows it happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.llm import LLMInterface

_SYSTEM_PROMPT = """You are the task-understanding component of a data-analysis agent.
Given a user's question and basic dataset information, restate what is being asked.
Do NOT plan tool calls and do NOT answer the question.

Respond with ONLY a JSON object, no prose:
{"objective": "<the question restated precisely>",
 "expected_output": "<the form the answer should take, e.g. a single number, a ranked list, a yes/no with test statistic>",
 "candidate_operations": ["<kinds of operation that may be needed, e.g. data quality inspection, group aggregation, hypothesis test, plot>"],
 "ambiguities": ["<anything in the question that is unclear or may need a data check>"]}
"""


@dataclass
class TaskUnderstanding:
    objective: str
    expected_output: str = ""
    candidate_operations: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    fallback: bool = False
    fallback_reason: str = ""


class TaskUnderstander:
    def __init__(self, llm: LLMInterface, max_attempts: int = 2) -> None:
        self.llm = llm
        self.max_attempts = max_attempts

    def understand(self, task: str, dataset_info: dict) -> TaskUnderstanding:
        user_prompt = f"Question: {task}\nDataset: {dataset_info}"
        last_error = "no attempt made"
        for _ in range(self.max_attempts):
            try:
                raw = self.llm.complete_json(_SYSTEM_PROMPT, user_prompt)
                return _parse(raw)
            except ValueError as exc:
                last_error = str(exc)
        return TaskUnderstanding(objective=task, fallback=True, fallback_reason=last_error)


def _parse(raw: object) -> TaskUnderstanding:
    if not isinstance(raw, dict):
        raise ValueError("response was not a JSON object")
    objective = raw.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("response is missing a non-empty 'objective'")
    return TaskUnderstanding(
        objective=objective.strip(),
        expected_output=str(raw.get("expected_output") or ""),
        candidate_operations=_string_list(raw.get("candidate_operations")),
        ambiguities=_string_list(raw.get("ambiguities")),
    )


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v) for v in value if str(v).strip()]
