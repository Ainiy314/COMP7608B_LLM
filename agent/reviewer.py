"""Independent candidate reviewer (round 4, B): a second agent role.

When a ``verification`` sensitivity run has shown that the answer's result
depends on a data-handling choice, two candidate results exist for the same
quantity. The analyst has already picked one, and in the round-4 smoke trial it
kept the as-computed value even when it called the other one "not robust"
(U13, U29): the analyst defends its first computation.

The reviewer is a separate LLM call with a separate, restricted context. It
sees the task text (which carries the dataset description), the two candidate
results, and the code-computed facts about the rows the treatment removed. It
does **not** see the analyst's reasoning, interpretations or draft answer. It
answers which candidate answers the task and why.

Its decision is not binding. When it differs from the analyst's choice the
analyst's answer is held once, the analyst sees the review, and the analyst
decides. Both choices are recorded, so the evaluation can score the reviewer's
choice and the analyst's final choice separately (``scripts/iteration_metrics.py``).

The candidates are labelled by what was done to the data, not "original" and
"alternative", and the as-computed one is not presented as the default.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from agent.llm import LLMInterface

if TYPE_CHECKING:
    from agent.state import AnalysisState, Observation

_SYSTEM_PROMPT = """You are an independent reviewer in a data-analysis team. You did not do the analysis.
The same quantity was computed twice; the two computations differ only in how some rows of the data were
treated. Decide which of the two results answers the task, judging from the task text, the description
of the data, and the facts about the rows in which the two computations differ.
Respond with ONLY a JSON object: {"choice": "A" or "B", "reason": "<one or two sentences>"}"""

ORIGINAL, ALTERNATIVE = "original", "alternative"


class CandidateReviewer:
    def __init__(self, llm: LLMInterface) -> None:
        self.llm = llm

    def review(self, state: "AnalysisState", verification: "Observation") -> dict[str, Any]:
        data = verification.data
        user = self.build_prompt(state, verification)
        try:
            raw = self.llm.complete_json(_SYSTEM_PROMPT, user)
        except Exception as exc:  # noqa: BLE001 - a failed review is recorded, never fatal
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "verification_step": verification.step}
        letter = str(raw.get("choice", "")).strip().upper()[:1]
        if letter not in ("A", "B"):
            return {"status": "error", "error": f"unusable choice {raw.get('choice')!r}", "verification_step": verification.step}
        return {
            "status": "ok",
            "verification_step": verification.step,
            "step": data.get("step"),
            "treatment": data.get("treatment"),
            "choice": ORIGINAL if letter == "A" else ALTERNATIVE,
            "reason": str(raw.get("reason", ""))[:600],
            "original": data.get("original"),
            "alternative": data.get("alternative"),
        }

    @staticmethod
    def build_prompt(state: "AnalysisState", verification: "Observation") -> str:
        data = verification.data
        removed = data.get("removed_values") or {}
        facts = [f"{data.get('rows_removed')} of {data.get('rows_before')} rows differ between the two computations."]
        if removed:
            facts.append(f"Values of {removed.get('column')!r} in those rows: {', '.join(removed.get('examples', []))}.")
            if "kept_max" in removed:
                facts.append(
                    f"In the other rows {removed.get('column')!r} ranges from {removed['kept_min']:g} to "
                    f"{removed['kept_max']:g} (median {removed['kept_median']:g})."
                )
        return "\n".join(
            [
                f"TASK: {state.task}",
                f"COLUMNS: {list(state.dataset_info.get('columns', {})) or list(state.dataframe.columns)}",
                "",
                f"RESULT A (all rows the computation used): {_text(data.get('original'))}",
                f"RESULT B (after {data.get('treatment')}): {_text(data.get('alternative'))}",
                "",
                "FACTS ABOUT THE ROWS THAT DIFFER:",
                *facts,
            ]
        )


def analyst_choice(answer: str, sources: list[int], verification: "Observation") -> str | None:
    """Which candidate the analyst's answer uses: by the numbers in its
    FINAL_ANSWER line first (in the round-4 trial an answer cited both steps but
    stated the as-computed value), else by its declared source steps when they
    name exactly one of the two. ``None`` when undecidable."""
    from agent.numbers import extract_numbers

    final = answer.rsplit("FINAL_ANSWER:", 1)[-1] if "FINAL_ANSWER:" in answer else ""
    stated = [m.value for m in extract_numbers(final)]
    matches = []
    for name, key in ((ORIGINAL, "original"), (ALTERNATIVE, "alternative")):
        candidate = _numbers(verification.data.get(key))
        if stated and candidate and any(_close(s, c) for s in stated for c in candidate[:3]):
            matches.append(name)
    if len(matches) == 1:
        return matches[0]
    # The final line cannot tell (a label, or both match): fall back to the declared sources.
    cites_alternative = verification.step in sources
    cites_original = verification.data.get("step") in sources
    if cites_alternative != cites_original:
        return ALTERNATIVE if cites_alternative else ORIGINAL
    return None


def _numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    return []


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-9, 1e-3 * abs(b))


def _text(value: Any, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."
