"""Judge an answer against a task's ground truth (rules: DECISION[D6]).

Every prompt asks the model to end with a ``FINAL_ANSWER: <value>`` line. When
that line exists it alone is judged, so a number that merely appears in the
surrounding explanation cannot score. Without it the whole answer is judged
leniently and ``basis`` says so: ``scoring_basis`` in the metrics reports how
many runs fell back, because those scores are weaker evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

from typing import TYPE_CHECKING, Any

from agent.numbers import extract_numbers
from evaluation.tasks import GroundTruth
from tools.base import ToolStatus
from tools.visualization import grouped_columns

if TYPE_CHECKING:
    from agent.state import Observation

BASIS_FINAL_LINE = "final_line"
BASIS_WHOLE_ANSWER = "whole_answer"

_FINAL_LINE_RE = re.compile(r"^[\s*_`#>-]*FINAL_ANSWER[\s*_`]*[:：][\s*_`]*(.*?)[\s*_`]*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class AnswerScore:
    correct: bool | None
    """``None`` = cannot be judged automatically (needs human review)."""
    accuracy: float | None
    """Graded score in [0, 1]; ``None`` when not judged automatically."""
    detail: str = ""
    basis: str = ""
    """What was judged: the final line, or the whole answer as a fallback."""


def final_statement(answer: str) -> str | None:
    """The text of the last non-empty ``FINAL_ANSWER:`` line, if any."""
    matches = [m.strip() for m in _FINAL_LINE_RE.findall(answer) if m.strip()]
    return matches[-1] if matches else None


def score_answer(ground_truth: GroundTruth, answer: str, observations: list["Observation"] | None = None) -> AnswerScore:
    """``observations`` (the run's tool steps) are needed only for ``chart``
    tasks; without them a chart task cannot be judged."""
    if ground_truth.type == "chart":
        if observations is None:
            return AnswerScore(correct=None, accuracy=None, detail="chart task: no run record to judge")
        return score_chart(ground_truth, answer, observations)
    if ground_truth.type == "manual":
        return AnswerScore(correct=None, accuracy=None, detail=f"manual review: {ground_truth.description}")
    final = final_statement(answer)
    text, basis = (final, BASIS_FINAL_LINE) if final is not None else (answer, BASIS_WHOLE_ANSWER)
    if ground_truth.type == "contains_all":
        score = _score_contains_all(ground_truth, text)
    elif ground_truth.type == "categorical":
        score = _score_categorical(ground_truth, text)
    else:
        score = _score_number(ground_truth, text)
    score.basis = basis
    return score


def _score_contains_all(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    lowered = answer.lower()
    found = [v for v in ground_truth.values if v.lower() in lowered]
    missing = [v for v in ground_truth.values if v not in found]
    return AnswerScore(
        correct=not missing,
        accuracy=len(found) / len(ground_truth.values),
        detail="all expected items present" if not missing else f"missing: {missing}",
    )


def _score_categorical(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    """Correct if a listed label appears as whole words; every label in
    ``values`` is an acceptable answer."""
    for label in ground_truth.values:
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", answer, re.IGNORECASE):
            return AnswerScore(correct=True, accuracy=1.0, detail=f"matched label {label!r}")
    return AnswerScore(correct=False, accuracy=0.0, detail=f"none of {ground_truth.values} stated")


def _score_number(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    """Correct if a judged number is within tolerance of the target or of an
    acceptable alternative, or (for tiny p-values) at or below ``accept_below``.
    Accuracy is the best relative closeness."""
    targets = [float(ground_truth.value or 0.0), *ground_truth.alternatives]

    mentions = extract_numbers(answer)
    if not mentions:
        return AnswerScore(correct=False, accuracy=0.0, detail="answer states no number")

    best_error, best_scale, correct = float("inf"), 1.0, False
    for mention in mentions:
        candidates = [(mention.value, mention.tolerance)]
        if mention.is_percent:
            candidates.append((mention.value / 100, mention.tolerance / 100))
        for value, rounding in candidates:
            if ground_truth.accept_below is not None and 0 <= value <= ground_truth.accept_below:
                return AnswerScore(correct=True, accuracy=1.0, detail=f"{value:g} is at or below {ground_truth.accept_below:g}")
            for target in targets:
                allowed = max(ground_truth.abs_tol, ground_truth.rel_tol * abs(target))
                error = abs(value - target)
                if error < best_error:
                    best_error, best_scale = error, max(abs(target), 1.0)
                if error <= allowed + rounding + 1e-9:
                    correct = True

    return AnswerScore(
        correct=correct,
        accuracy=max(0.0, 1.0 - best_error / best_scale),
        detail=f"closest stated number is {best_error:g} from an accepted value",
    )


def _column_matches(expected: str, actual: Any) -> bool:
    return isinstance(actual, str) and expected.strip().lower() in actual.strip().lower()


def chart_problems(ground_truth: GroundTruth, observation: "Observation") -> list[str]:
    """Why one visualization step is not the expected chart (empty = it is)."""
    spec, args, data = ground_truth.chart, dict(observation.tool_input or {}), observation.data or {}
    if args.get("kind") in ("bar", "box"):
        # Judge the columns the tool actually used (``x`` = values, ``group_by`` =
        # groups), whichever way the call named them.
        value, group = grouped_columns(args.get("x"), args.get("y"), args.get("group_by"))
        args.update(x=data.get("value_column", value), group_by=data.get("group_column", group), y=None)
    problems = []
    if args.get("kind") != spec["kind"]:
        problems.append(f"kind {args.get('kind')!r} instead of {spec['kind']!r}")
    for name in ("x", "y", "group_by"):
        if name in spec and not _column_matches(spec[name], args.get(name)):
            problems.append(f"{name}={args.get(name)!r} instead of {spec[name]!r}")
    expect = ground_truth.expect
    if "n" in expect and data.get("n") != int(expect["n"]):
        problems.append(f"{data.get('n')} points instead of {int(expect['n'])}")
    if "n_groups" in expect:
        groups = data.get("groups") or data.get("categories") or []
        if len(groups) != int(expect["n_groups"]):
            problems.append(f"{len(groups)} groups instead of {int(expect['n_groups'])}")
    if "y_max" in expect:
        y_max = data.get("y_max")
        if not isinstance(y_max, (int, float)) or abs(y_max - expect["y_max"]) > 0.005 * abs(expect["y_max"]):
            problems.append(f"highest value {y_max} instead of {expect['y_max']:g}")
    return problems


def score_chart(ground_truth: GroundTruth, answer: str, observations: list["Observation"]) -> AnswerScore:
    """Correct when some successful visualization step drew the expected chart
    from correctly prepared data and, if the task asks for a conclusion, the
    answer states it. Accuracy is the share of these parts that hold."""
    charts = [o for o in observations if o.tool_name == "visualization" and o.status == ToolStatus.SUCCESS]
    if not charts:
        chart_ok, detail = False, "no chart was drawn"
    else:
        best = min((chart_problems(ground_truth, o) for o in charts), key=len)
        chart_ok = not best
        detail = "expected chart drawn" if chart_ok else "closest chart: " + "; ".join(best)
    parts = [chart_ok]
    if ground_truth.values:
        final = final_statement(answer)
        conclusion = _score_categorical(ground_truth, final if final is not None else answer)
        parts.append(bool(conclusion.correct))
        detail += f"; conclusion: {conclusion.detail}"
    return AnswerScore(correct=all(parts), accuracy=sum(parts) / len(parts), detail=detail)
