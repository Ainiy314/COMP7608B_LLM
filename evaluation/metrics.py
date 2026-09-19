"""Metrics over evaluation runs (CLAUDE.md section 14).

Every metric below is computed from recorded runs, and each definition is
explicit so it can be reviewed (DECISION[D7]):

* **Task success rate** -- fraction of auto-judgeable runs whose final answer
  is correct. A run that crashed counts as incorrect.
* **Result accuracy** -- mean graded score (0-1) of the final answer.
* **Recovery rate** -- among runs whose *first* candidate answer was wrong,
  the fraction whose *final* answer is right. Exact because every candidate
  answer is recorded and scored, not only the last.
* **Verification effectiveness** -- over candidate answers that were verified:
  ``detection_rate`` = P(flagged | answer wrong), ``false_alarm_rate`` =
  P(flagged | answer right). Reported as a pair, since a verifier that flags
  everything has perfect detection and is useless.
* **Tool selection appropriateness** -- fraction of tool selections that fall
  in the task's ``valid_tools`` set (several tools may be valid). This is
  the coarse, task-level notion; whether a tool was suitable *given the
  state at that step* needs human or rubric review.
* **Efficiency** -- per-run means of steps, tool calls, LLM calls, tokens and
  latency, plus cost per correct answer (verification costs are included,
  so a system that is more accurate but far more expensive shows it).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class RunRecord:
    """Outcome of one system on one task (one repeat)."""

    task_id: str
    category: str
    system: str
    repeat: int
    seed: int
    valid_tools: list[str]
    attempts: list[dict[str, Any]] = field(default_factory=list)
    """Each candidate final answer: ``answer``, ``verified`` (True/False/None),
    ``accepted``, ``correct`` (True/False/None), ``accuracy``."""
    selected_tools: list[str] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    """Set if the run crashed; such a run counts as an incorrect answer."""
    trajectory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def final(self) -> dict[str, Any] | None:
        accepted = [a for a in self.attempts if a.get("accepted")]
        return (accepted or self.attempts or [None])[-1]

    @property
    def first(self) -> dict[str, Any] | None:
        return self.attempts[0] if self.attempts else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _final_correct(run: RunRecord) -> bool | None:
    """``None`` = not auto-judgeable; a crashed run is a failure."""
    if run.final is None:
        return False if run.error else None
    return run.final.get("correct")


def task_success_rate(runs: list[RunRecord]) -> float | None:
    return _mean([1.0 if c else 0.0 for r in runs if (c := _final_correct(r)) is not None])


def result_accuracy(runs: list[RunRecord]) -> float | None:
    scores = []
    for run in runs:
        if run.final is None:
            if run.error:
                scores.append(0.0)
        elif run.final.get("accuracy") is not None:
            scores.append(float(run.final["accuracy"]))
    return _mean(scores)


def recovery_rate(runs: list[RunRecord]) -> dict[str, Any]:
    started_wrong = [r for r in runs if r.first is not None and r.first.get("correct") is False]
    recovered = [r for r in started_wrong if _final_correct(r)]
    return {
        "rate": len(recovered) / len(started_wrong) if started_wrong else None,
        "n_first_attempt_wrong": len(started_wrong),
        "n_recovered": len(recovered),
    }


def verification_effectiveness(runs: list[RunRecord]) -> dict[str, Any]:
    judged = [a for r in runs for a in r.attempts if a.get("verified") is not None and a.get("correct") is not None]
    wrong = [a for a in judged if not a["correct"]]
    right = [a for a in judged if a["correct"]]
    return {
        "detection_rate": (sum(1 for a in wrong if a["verified"] is False) / len(wrong)) if wrong else None,
        "false_alarm_rate": (sum(1 for a in right if a["verified"] is False) / len(right)) if right else None,
        "n_wrong_answers": len(wrong),
        "n_right_answers": len(right),
    }


def tool_selection_appropriateness(runs: list[RunRecord]) -> dict[str, Any]:
    selections = [(tool, run.valid_tools) for run in runs if run.valid_tools for tool in run.selected_tools]
    appropriate = sum(1 for tool, valid in selections if tool in valid)
    return {
        "rate": appropriate / len(selections) if selections else None,
        "n_selections": len(selections),
    }


def efficiency(runs: list[RunRecord]) -> dict[str, Any]:
    def per_run(extract: Callable[[RunRecord], float]) -> float | None:
        return _mean([extract(r) for r in runs if r.cost])

    def tokens(r: RunRecord) -> float:
        llm = r.cost.get("llm", {})
        return float(llm.get("prompt_tokens", 0) + llm.get("completion_tokens", 0))

    def latency(r: RunRecord) -> float:
        return float(r.cost.get("llm", {}).get("latency_ms", 0.0)) + float(r.cost.get("tool_latency_ms", 0.0))

    n_correct = sum(1 for r in runs if _final_correct(r))
    total_tokens = sum(tokens(r) for r in runs if r.cost)
    total_tool_calls = sum(r.cost.get("tool_calls", 0) for r in runs if r.cost)
    return {
        "mean_steps": per_run(lambda r: float(r.cost.get("steps", 0))),
        "mean_tool_calls": per_run(lambda r: float(r.cost.get("tool_calls", 0))),
        "mean_llm_calls": per_run(lambda r: float(r.cost.get("llm", {}).get("calls", 0))),
        "mean_tokens": per_run(tokens),
        "mean_latency_ms": per_run(latency),
        "tokens_per_correct_answer": total_tokens / n_correct if n_correct else None,
        "tool_calls_per_correct_answer": total_tool_calls / n_correct if n_correct else None,
    }


def summarize(runs: list[RunRecord]) -> dict[str, Any]:
    return {
        "n_runs": len(runs),
        "n_crashed": sum(1 for r in runs if r.error),
        "n_needs_manual_review": sum(1 for r in runs if r.final is not None and r.final.get("correct") is None),
        "task_success_rate": task_success_rate(runs),
        "result_accuracy": result_accuracy(runs),
        "recovery": recovery_rate(runs),
        "verification": verification_effectiveness(runs),
        "tool_selection": tool_selection_appropriateness(runs),
        "efficiency": efficiency(runs),
    }


def summarize_by(runs: list[RunRecord], key: Callable[[RunRecord], str] = lambda r: r.system) -> dict[str, dict[str, Any]]:
    """Summaries per group, e.g. per system (default) or per ``r.category``."""
    groups: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return {name: summarize(group) for name, group in groups.items()}
