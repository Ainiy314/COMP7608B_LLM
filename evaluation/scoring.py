"""Judge an answer against a task's ground truth (rules: DECISION[D6]).

Every prompt asks the model to end with a ``FINAL_ANSWER: <value>`` line. When
that line exists it alone is judged, so a number that merely appears in the
surrounding explanation cannot score. Without it the whole answer is judged
leniently and ``basis`` says so: ``scoring_basis`` in the metrics reports how
many runs fell back, because those scores are weaker evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent.numbers import extract_numbers
from evaluation.tasks import GroundTruth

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


def score_answer(ground_truth: GroundTruth, answer: str) -> AnswerScore:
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
