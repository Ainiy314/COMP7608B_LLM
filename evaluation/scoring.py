"""Judge an answer against a task's ground truth (rules: DECISION[D6])."""

from __future__ import annotations

from dataclasses import dataclass

from agent.numbers import extract_numbers
from evaluation.tasks import GroundTruth


@dataclass
class AnswerScore:
    correct: bool | None
    """``None`` = cannot be judged automatically (needs human review)."""
    accuracy: float | None
    """Graded score in [0, 1]; ``None`` when not judged automatically."""
    detail: str = ""


def score_answer(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    if ground_truth.type == "manual":
        return AnswerScore(correct=None, accuracy=None, detail=f"manual review: {ground_truth.description}")
    if ground_truth.type == "contains_all":
        return _score_contains_all(ground_truth, answer)
    return _score_number(ground_truth, answer)


def _score_contains_all(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    lowered = answer.lower()
    found = [v for v in ground_truth.values if v.lower() in lowered]
    missing = [v for v in ground_truth.values if v not in found]
    return AnswerScore(
        correct=not missing,
        accuracy=len(found) / len(ground_truth.values),
        detail="all expected items present" if not missing else f"missing: {missing}",
    )


def _score_number(ground_truth: GroundTruth, answer: str) -> AnswerScore:
    """Correct if *any* number in the answer is within tolerance of the target.
    Lenient by design: an answer that lists many numbers can match by chance,
    so keep task questions specific. Accuracy is the best relative closeness."""
    target = float(ground_truth.value or 0.0)
    allowed = max(ground_truth.abs_tol, ground_truth.rel_tol * abs(target))

    mentions = extract_numbers(answer)
    if not mentions:
        return AnswerScore(correct=False, accuracy=0.0, detail="answer states no number")

    best_error, correct = float("inf"), False
    for mention in mentions:
        candidates = [(mention.value, mention.tolerance)]
        if mention.is_percent:
            candidates.append((mention.value / 100, mention.tolerance / 100))
        for value, rounding in candidates:
            error = abs(value - target)
            best_error = min(best_error, error)
            if error <= allowed + rounding + 1e-9:
                correct = True

    scale = max(abs(target), 1.0)
    return AnswerScore(
        correct=correct,
        accuracy=max(0.0, 1.0 - best_error / scale),
        detail=f"closest stated number is {best_error:g} from {target:g}",
    )
