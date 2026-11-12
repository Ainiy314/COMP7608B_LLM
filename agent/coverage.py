"""Finding coverage A7 (RELIABILITY.md 6.3): a data-quality problem that
``data_inspection`` reported in a column the answer was computed from must
not go unmentioned.

For every inspection finding of a value-level kind (missing values, text in a
numeric column, outliers, negative values) whose column is used by the
answer's source chain, the answer must say how that column was handled. The
model says it in ``data_handling`` next to the final answer::

    "data_handling": [{"column": "cnt", "issue": "outliers", "handling": "excluded cnt == 99999"}]

* a finding in a used column with no handling statement for that column
  -> unstable: the answer may silently rest on values the inspection flagged;
* every such finding has a statement -> pass with a disclosed choice (the
  statement is recorded, not verified: saying "kept" passes as well);
* no such finding -> pass;
* the answer's source could not be determined -> unable to check.

Whole-row duplicates are left to the duplicate-sensitivity check, and
duplicates on a column subset are not a problem of the values, so neither
kind takes part.

"Used" is exact for structured tools (a column named in the arguments) and a
text match for code and SQL (the column name occurs in the snippet). Only
findings from ``data_inspection`` count: findings the model reports itself
carry no column.

The check never asks the model to change its answer. It asks the model to
decide, which is the step the formal-v2 runs skipped (U13, U14: the outlier
was reported at step 1 and never mentioned again).
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from agent.provenance import source_chain
from agent.state import OUTCOME_PASS, OUTCOME_PASS_DISCLOSED, OUTCOME_UNABLE, OUTCOME_UNSTABLE, VerificationResult
from tools.base import ToolStatus

if TYPE_CHECKING:
    from agent.state import AnalysisState, DataQualityFinding, Observation

CHECK_NAME = "finding_coverage"

COVERED_KINDS = ("missing_values", "non_numeric_text", "outliers", "negative_values")
_FREE_TEXT_KEYS = ("code", "query")
_NOT_A_USE = {"data_inspection"}


_IN_TEXT = re.compile(r'data_handling"?\s*[:=]\s*(\[.*?\])', re.DOTALL)


def data_handling_from_text(text: str | None) -> list[dict[str, str]] | None:
    """A ``data_handling`` list the model wrote into the answer text instead
    of the JSON field (the first A7 trial: 30 of 38 rejected runs did this).
    Only a well-formed JSON list counts."""
    if not text:
        return None
    for match in _IN_TEXT.finditer(text):
        try:
            found = normalize_data_handling(json.loads(match.group(1)))
        except ValueError:
            continue
        if found:
            return found
    return None


def normalize_data_handling(raw: Any) -> list[dict[str, str]] | None:
    """The model's ``data_handling`` as a list of ``{"column", "issue",
    "handling"}``, or ``None`` when nothing usable was stated. Never raises.
    An entry needs a column and a non-empty handling statement."""
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    entries: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        column = item.get("column")
        handling = item.get("handling")
        if not isinstance(column, str) or not column.strip():
            continue
        if not isinstance(handling, str) or not handling.strip():
            continue
        issue = item.get("issue")
        entries.append(
            {
                "column": column.strip(),
                "issue": issue.strip() if isinstance(issue, str) else "",
                "handling": handling.strip(),
            }
        )
    return entries or None


class FindingCoverageCheck:
    """A7. Called with the source steps provenance verified, like the
    declaration check, because "used by the answer" means used by its chain."""

    name = CHECK_NAME

    def check(
        self,
        state: "AnalysisState",
        verified_source_steps: list[int],
        data_handling: list[dict[str, str]] | None,
    ) -> VerificationResult:
        findings = [f for f in state.findings if f.source == "inspection" and f.kind in COVERED_KINDS and f.column]
        if not findings:
            return VerificationResult(
                passed=True, reason="no data_inspection finding on a value-level problem", method=self.name
            )
        if not verified_source_steps:
            return VerificationResult(
                passed=False,
                reason="the answer's source steps are undetermined, so it is unknown which flagged columns it uses",
                method=self.name,
                outcome=OUTCOME_UNABLE,
            )

        chain = source_chain(state, verified_source_steps)
        used_by = _columns_used(state, chain)
        relevant = [f for f in findings if _key(f.column) in used_by]
        if not relevant:
            return VerificationResult(
                passed=True,
                reason=f"no flagged column is used by the source chain {chain}",
                method=self.name,
                evidence={"chain": chain},
            )

        stated = {_key(e["column"]): e for e in (data_handling or [])}
        covered = [f for f in relevant if _key(f.column) in stated]
        uncovered = [f for f in relevant if _key(f.column) not in stated]
        evidence = {
            "chain": chain,
            "relevant": [_describe(f, used_by) for f in relevant],
            "uncovered": [_describe(f, used_by) for f in uncovered],
            "data_handling": list(data_handling or []),
        }
        if uncovered:
            lines = "; ".join(
                f"column {f.column!r}: {f.description} (data_inspection, step {f.step}; used in step(s) {used_by[_key(f.column)]})"
                for f in uncovered
            )
            example = ", ".join(
                f'{{"column": "{c}", "issue": "<the problem>", "handling": "<what you did and why>"}}'
                for c in dict.fromkeys(f.column for f in uncovered)
            )
            reason = (
                f"data_inspection flagged values in columns this answer is computed from, and the answer does not say "
                f"how they were handled: {lines}. Decide whether the task wants these values in the result: if not, "
                f"recompute without them; if yes, keep the answer. Either way, put a top-level key in your JSON "
                f"response, next to \"final_answer\" (not inside the answer text): "
                f'"data_handling": [{example}].'
            )
            return VerificationResult(
                passed=False, reason=reason, method=self.name, evidence=evidence, outcome=OUTCOME_UNSTABLE
            )
        reason = "handling stated for every flagged column the answer uses: " + "; ".join(
            f"{stated[_key(f.column)]['column']}: {stated[_key(f.column)]['handling']}" for f in covered
        )
        return VerificationResult(
            passed=True, reason=reason, method=self.name, evidence=evidence, outcome=OUTCOME_PASS_DISCLOSED
        )


def _columns_used(state: "AnalysisState", chain: list[int], findings: list[Any] | None = None) -> dict[str, list[int]]:
    """Normalized column name -> chain steps that use it. Columns are the ones
    the data had at some point (inspection findings name them)."""
    candidates = {_key(f.column): f.column for f in (state.findings if findings is None else findings) if f.column}
    used: dict[str, list[int]] = {}
    by_step = {o.step: o for o in state.observations}
    for step in chain:
        obs = by_step.get(step)
        if obs is None or obs.status is not ToolStatus.SUCCESS or obs.tool_name in _NOT_A_USE:
            continue
        for key, column in candidates.items():
            if _uses(obs, column):
                used.setdefault(key, []).append(step)
    return used


def _uses(obs: "Observation", column: str) -> bool:
    for name, value in (obs.tool_input or {}).items():
        if name in _FREE_TEXT_KEYS:
            if isinstance(value, str) and _in_text(column, value):
                return True
        elif _names_column(value, column):
            return True
    return False


def _names_column(value: Any, column: str) -> bool:
    if isinstance(value, str):
        return _key(value) == _key(column)
    if isinstance(value, (list, tuple)):
        return any(_names_column(v, column) for v in value)
    if isinstance(value, dict):
        return any(_names_column(v, column) for v in value.values())
    return False


def _in_text(column: str, text: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(column)}(?![\w])", text) is not None


def _key(column: str | None) -> str:
    return (column or "").strip().lower()


def _describe(finding: "DataQualityFinding", used_by: dict[str, list[int]]) -> dict[str, Any]:
    return {
        "column": finding.column,
        "kind": finding.kind,
        "count": finding.count,
        "step": finding.step,
        "description": finding.description,
        "used_in_steps": used_by.get(_key(finding.column), []),
    }


# ---- round 4: reliability flag and pre-answer review -------------------------
#
# Verification is now a tool the agent chooses (``tools/verification.py``).
# The functions below never block an answer by themselves. They compute, from
# the run record, which flagged columns the answer's computation used and
# whether a verification step examined them. ``reliability_flag`` labels every
# accepted answer (all systems, for detection / false-alarm rates);
# ``review_facts`` is what the one pre-answer review shows the agent.

VERIFICATION_TOOL = "verification"
FLAG_NO_FINDINGS = "no_findings"
FLAG_VERIFIED = "verified"
FLAG_SENSITIVE = "sensitive"
FLAG_UNVERIFIED = "unverified_choice"
FLAG_DISAGREEMENT = "disagreement"
FLAG_UNKNOWN_SOURCE = "source_unknown"
FLAGS_FOR_REVIEW = frozenset({FLAG_SENSITIVE, FLAG_UNVERIFIED, FLAG_DISAGREEMENT, FLAG_UNKNOWN_SOURCE})


def _verification_steps(state: "AnalysisState") -> list["Observation"]:
    return [o for o in state.observations if o.tool_name == VERIFICATION_TOOL and o.status is ToolStatus.SUCCESS]


def examined_columns(state: "AnalysisState") -> set[str]:
    """Columns a successful sensitivity or range check looked at."""
    columns = set()
    for obs in _verification_steps(state):
        if obs.tool_input.get("mode") in ("sensitivity", "range_check") and obs.tool_input.get("column"):
            columns.add(_key(str(obs.tool_input["column"])))
    return columns


def _analysis_chain(state: "AnalysisState", sources: list[int]) -> list[int]:
    """The source chain, with a verification step replaced by the step it
    examined (an answer may quote the alternative result of a sensitivity run)."""
    by_step = {o.step: o for o in state.observations}
    expanded = set(sources)
    for step in sources:
        obs = by_step.get(step)
        if obs is not None and obs.tool_name == VERIFICATION_TOOL:
            try:
                expanded.add(int(obs.tool_input.get("step")))
            except (TypeError, ValueError):
                pass
    return [s for s in source_chain(state, sorted(expanded)) if by_step.get(s) is None or by_step[s].tool_name != VERIFICATION_TOOL]


def _value_findings(state: "AnalysisState") -> list[Any]:
    """Value-level findings of ``data_inspection``. When the agent's own
    inspections reported none (it never inspected, or only looked at one
    aspect such as missing values), the review establishes them itself: the same
    inspection, run by code on the data as the run received it (no model call;
    the same for every system). They are marked ``source="review"`` and are
    facts for the review and the flag only; they are not added to the state."""
    own = [f for f in state.findings if f.source == "inspection" and f.kind in COVERED_KINDS and f.column]
    if own:
        return own
    frame = state.initial_dataframe if state.initial_dataframe is not None else state.dataframe
    if frame is None:
        return []
    from types import SimpleNamespace

    from tools.data_inspection import DataInspectionTool

    result = DataInspectionTool().run(SimpleNamespace(dataframe=frame), aspect="quality")
    issues = (result.data or {}).get("quality_issues") or [] if result.ok else []
    return [
        SimpleNamespace(step=0, kind=i["kind"], description=i["detail"], column=i.get("column"), count=i.get("count"), source="review")
        for i in issues
        if i["kind"] in COVERED_KINDS and i.get("column")
    ]


def review_facts(state: "AnalysisState", sources: list[int]) -> dict[str, Any]:
    """What the code can establish about the answer's dependence on flagged
    data: findings in used columns that no verification examined, and
    verification results on chain steps that showed a dependence or a
    disagreement. Facts only; the agent decides what to do with them."""
    findings = _value_findings(state)
    chain = _analysis_chain(state, sources) if sources else []
    used_by = _columns_used(state, chain, findings) if chain else {}
    examined = examined_columns(state)
    unverified = [_describe(f, used_by) for f in findings if _key(f.column) in used_by and _key(f.column) not in examined]
    sensitive, disagreeing = [], []
    for obs in _verification_steps(state):
        try:
            target = int(obs.tool_input.get("step"))
        except (TypeError, ValueError):
            continue
        if target not in chain:
            continue
        if obs.data.get("mode") == "sensitivity" and obs.data.get("changed"):
            sensitive.append({"verification_step": obs.step, "step": target, "treatment": obs.data.get("treatment")})
        if obs.data.get("mode") == "recompute" and obs.data.get("agree") is False:
            disagreeing.append({"verification_step": obs.step, "step": target, "second_tool": obs.data.get("second_tool")})
    return {
        "sources": list(sources),
        "chain": chain,
        "n_findings": len(findings),
        "unverified": unverified,
        "sensitive": sensitive,
        "disagreements": disagreeing,
        "examined_columns": sorted(examined),
    }


def reliability_flag(state: "AnalysisState", sources: list[int] | None) -> dict[str, Any]:
    """The accepted answer's label, from ``review_facts``. Worst first:
    an unresolved recompute disagreement; a flagged column used but never
    examined; a verified dependence on a data-handling choice (both results
    exist, a person should know); otherwise verified, or no findings."""
    if not sources:
        has_findings = bool(_value_findings(state))
        flag = FLAG_UNKNOWN_SOURCE if has_findings else FLAG_NO_FINDINGS
        return {"flag": flag, "for_review": flag in FLAGS_FOR_REVIEW, "facts": {"sources": []}}
    facts = review_facts(state, sources)
    if facts["disagreements"]:
        flag = FLAG_DISAGREEMENT
    elif facts["unverified"]:
        flag = FLAG_UNVERIFIED
    elif facts["sensitive"]:
        flag = FLAG_SENSITIVE
    elif facts["n_findings"] and (facts["examined_columns"] or _verification_steps(state)):
        flag = FLAG_VERIFIED
    else:
        flag = FLAG_NO_FINDINGS if not facts["unverified"] else FLAG_UNVERIFIED
    return {"flag": flag, "for_review": flag in FLAGS_FOR_REVIEW, "facts": facts}


def review_text(facts: dict[str, Any]) -> str:
    """The facts as the state shows them during the review."""
    lines = []
    for item in facts["unverified"]:
        lines.append(
            f"  - column {item['column']!r} ({item['kind']}: {item['description']}) is used by step(s) "
            f"{item['used_in_steps']}; no verification step has examined it"
        )
    for item in facts["sensitive"]:
        lines.append(
            f"  - verification step {item['verification_step']}: the result of step {item['step']} changes "
            f"under {item['treatment']}"
        )
    for item in facts["disagreements"]:
        lines.append(
            f"  - verification step {item['verification_step']}: {item['second_tool']} disagrees with step {item['step']}"
        )
    return "\n".join(lines)
