"""Extract and compare numbers written in free text.

Shared by final-answer verification (``agent/answer_checks.py``: is every
number the answer cites backed by a tool output?) and by answer scoring
(``evaluation/scoring.py``: does the answer contain the ground-truth
number?). Pure functions, no LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Optional thousands separators must be groups of exactly three digits, so
# "3,4" is two numbers but "1,234" is one. The lookbehind stops matches inside
# identifiers such as "ORD00070".
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
_SUFFIX_RE = re.compile(r"\s?(%|[kK]\b|thousand\b|million\b|billion\b)")
_SCALES = {"k": 1e3, "thousand": 1e3, "million": 1e6, "billion": 1e9}


@dataclass(frozen=True)
class NumberMention:
    text: str
    value: float
    """Value with any k/thousand/million/billion suffix applied."""
    tolerance: float
    """Half a unit in the last written digit: how far the true value may
    be from ``value`` if the writer merely rounded."""
    is_percent: bool = False
    start: int = field(default=0, compare=False)


def extract_numbers(text: str) -> list[NumberMention]:
    mentions: list[NumberMention] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        digits = raw.replace(",", "")
        mantissa, _, exponent = digits.lower().partition("e")
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        scale, is_percent = 10.0 ** int(exponent or 0), False
        suffix = _SUFFIX_RE.match(text, match.end())
        if suffix:
            token = suffix.group(1).lower()
            if token == "%":
                is_percent = True
            else:
                scale *= _SCALES[token]
        mentions.append(
            NumberMention(
                text=raw,
                value=float(mantissa) * scale,
                tolerance=0.5 * 10 ** (-decimals) * scale,
                is_percent=is_percent,
                start=match.start(),
            )
        )
    return mentions


def evidence_values(texts: list[str]) -> list[float]:
    """All numbers appearing in ``texts`` (e.g. JSON dumps of tool outputs)."""
    return [m.value for text in texts for m in extract_numbers(text)]


def is_supported(mention: NumberMention, evidence: list[float]) -> bool:
    """Whether ``mention`` equals some evidence value up to rounding. A
    percentage also matches the corresponding fraction (12.5% <-> 0.125)."""
    candidates = [mention.value]
    if mention.is_percent:
        candidates.append(mention.value / 100)
    tolerances = [mention.tolerance, mention.tolerance / 100 if mention.is_percent else mention.tolerance]
    for value, tol in zip(candidates, tolerances):
        slack = tol + 1e-9 + 1e-9 * abs(value)
        if any(abs(v - value) <= slack for v in evidence):
            return True
    return False
