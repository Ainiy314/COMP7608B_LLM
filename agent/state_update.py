"""Analysis-state update after an observation / verification.

The workflow step "Observation -> Analysis State Update" (CLAUDE.md section 3).
Beyond recording the raw result, the state is updated with what the result
*means* for later decisions: data-quality facts established by inspection, and
data-quality problems that a verification failure exposed. Deterministic and
LLM-free: it reads structured tool output, never free text.
"""

from __future__ import annotations

from agent.state import BLOCKING_OUTCOMES, AnalysisState, DataQualityFinding, Observation, VerificationResult
from tools.base import ToolStatus


def update_after_observation(state: AnalysisState, observation: Observation) -> list[DataQualityFinding]:
    """Add the data-quality findings a successful data_inspection reports."""
    if observation.status is not ToolStatus.SUCCESS or observation.tool_name != "data_inspection":
        return []

    added: list[DataQualityFinding | None] = []
    issues = observation.data.get("quality_issues")
    if issues is not None:
        for issue in issues:
            added.append(
                state.add_finding(
                    kind=issue["kind"],
                    description=issue["detail"],
                    column=issue.get("column"),
                    count=issue.get("count"),
                )
            )
    else:  # narrower inspections (aspect='missing' / 'duplicates') report the same facts in other keys
        for column, count in (observation.data.get("missing_counts") or {}).items():
            if count:
                added.append(state.add_finding("missing_values", f"{count} blank values", column=column, count=count))
        if observation.data.get("n_duplicate_rows"):
            count = observation.data["n_duplicate_rows"]
            scope = observation.data.get("scoped_to")
            if scope:
                added.append(
                    state.add_finding(
                        "duplicates_in_columns",
                        f"{count} rows repeat an earlier row on columns {scope} only (NOT whole-row duplicates)",
                        column=", ".join(scope),
                        count=count,
                    )
                )
            else:
                added.append(state.add_finding("duplicates", f"{count} rows are exact duplicates of an earlier row", count=count))
    return [f for f in added if f is not None]


# Verification methods whose failure reveals a data-quality problem, with the
# finding kind it establishes.
_FINDING_FROM_VERIFICATION = {
    "duplicate_sensitivity": "duplicates_affect_result",
    "suspicious_output": "suspicious_result",
}


def update_after_verification(state: AnalysisState, verification: VerificationResult) -> list[DataQualityFinding]:
    """Turn a data-quality verification failure into a finding, so later
    decisions know the data issue -- not only that a check failed."""
    # A combined result lists every check that did not plainly pass; a single
    # check's result stands for itself.
    problems = verification.issues or [
        {"method": verification.method, "outcome": verification.outcome, "reason": verification.reason}
    ]
    added = []
    for problem in problems:
        kind = _FINDING_FROM_VERIFICATION.get(problem["method"])
        if kind is None or problem["outcome"] not in BLOCKING_OUTCOMES:
            continue
        finding = state.add_finding(kind, problem["reason"], source="verification")
        if finding:
            added.append(finding)
    return added
