"""Render an ``AnalysisState`` as the text the LLM decides from.

Every tool-selection decision is made from this rendering, so it must carry
what the decision depends on: the task and objective, what has been done and
what each action actually returned, the data-quality facts established so
far, what failed (so it is not repeated unchanged), and where verification
stands. Results appear in the compact form each tool defines
(``Tool.describe_result``), never as raw DataFrames or images.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tools.base import truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState, CompletedAction

_MAX_FINDINGS_SHOWN = 20
_MAX_ARGUMENT_CHARS = 400


def render_state_for_llm(state: "AnalysisState") -> str:
    lines = [f"ORIGINAL TASK: {state.task}", f"OBJECTIVE: {state.current_objective or '(not set)'}"]
    if state.expected_output:
        lines.append(f"EXPECTED OUTPUT: {state.expected_output}")
    if state.current_subtask:
        lines.append(f"CURRENT SUBTASK: {state.current_subtask}")
    if state.candidate_operations:
        lines.append(f"OPERATIONS THAT MAY BE NEEDED (hints, not a plan): {state.candidate_operations}")
    lines.append(f"DATASET: {state.dataset_info}")
    lines.append(_working_dataset_line(state))

    lines.append("")
    lines.extend(_findings_section(state))

    lines.append("")
    lines.extend(_actions_section(state))

    failed = state.failed_actions()
    if failed:
        lines.append("")
        lines.append("FAILED OR REJECTED ATTEMPTS (do not repeat unchanged):")
        for action in failed:
            outcome = "error" if action.status == "error" else "verification FAIL"
            lines.append(f"  - step {action.step} {action.tool}({_arguments_text(action.arguments)}) [{outcome}]")
    unstable = [a for a in state.completed_actions if a.verification == "UNSTABLE"]
    if unstable:
        lines.append("")
        lines.append("UNSTABLE RESULTS (not failures; the same call unchanged gives the same result):")
        for action in unstable:
            lines.append(f"  - step {action.step} {action.tool}({_arguments_text(action.arguments)})")
    rejected = state.rejected_answers()  # an answer held for review is not shown as rejected
    if rejected:
        why = "failed verification" if rejected[-1].outcome == "failure" else "rests on an unstable result"
        lines.append(f"REJECTED FINAL ANSWER ({why}): {rejected[-1].answer!r}")
    held = [a for a in state.answer_attempts if a.origin == "review"]
    if held and state.review_note:
        lines.append(
            f"ANSWER HELD ONCE FOR REVIEW: {held[-1].answer!r}. Established from the run record "
            "(facts, not a judgement of the answer):"
        )
        lines.append(state.review_note)
    review = state.candidate_review
    if review and review.get("status") == "ok" and not review.get("agrees"):
        lines.append(
            f"INDEPENDENT REVIEW of verification step {review['verification_step']} (a reviewer who saw the task, "
            f"both results and the facts about the differing rows, not your reasoning): it chose the result "
            f"{'after ' + str(review['treatment']) if review['choice'] == 'alternative' else 'on all rows as computed'}. "
            f"Reason: {review['reason']}"
        )
    if state.failures:
        lines.append(f"FAILURES: {state.failures}")

    lines.append("")
    lines.append(_verification_line(state))
    if state.revisions:
        revision = state.revisions[-1]
        lines.append(f"LAST REVISION: action={revision.action} should_retry={revision.should_retry} ({revision.trigger_reason})")
    for budget in state.exhausted_budgets():
        lines.append(_NO_RETRIES_LEFT[budget])
    if state.unresolved_questions:
        lines.append(f"UNRESOLVED QUESTIONS: {state.unresolved_questions}")
    return "\n".join(lines)


# Shown once a retry budget has refused a retry (RELIABILITY.md section 11).
_NO_RETRIES_LEFT = {
    "tool_error": (
        "NO RETRIES LEFT FOR TOOL ERRORS: do not try the call that raised again. Take a different route "
        "(another tool or another computation), or answer from the results that passed their checks."
    ),
    "check": (
        "NO REVISIONS LEFT FOR CHECK RESULTS: a further failed or unstable result will not be revised. "
        "Answer from the results that passed their checks and state what could not be established."
    ),
}


def _working_dataset_line(state: "AnalysisState") -> str:
    """The shape every tool will read now, and which steps changed it."""
    rows, columns = len(state.dataframe), len(state.dataframe.columns)
    text = f"WORKING DATASET (what every tool reads): {rows} rows x {columns} columns"
    raw_rows = state.dataset_info.get("n_rows")
    undone = [c for c in state.working_frame_changes if c.get("rolled_back")]
    if undone:
        steps = ", ".join(f"step {c['step']}" for c in undone)
        undone_text = f"; the change made by {steps} was undone because that step failed its check"
    else:
        undone_text = ""
    effective = state.effective_frame_changes()
    if not effective:
        return text + " (unchanged from the input" + undone_text + ")"
    changes = "; ".join(_change_text(c) for c in effective)
    return text + f" (input had {raw_rows} rows; changed by {changes}{undone_text})"


def _change_text(change: dict) -> str:
    text = f"step {change['step']} {change['tool']}: {change['rows_before']} -> {change['rows_after']} rows"
    same_shape = change["rows_before"] == change["rows_after"] and change["columns_before"] == change["columns_after"]
    return text + (" (values or types changed)" if same_shape else "")


def _findings_section(state: "AnalysisState") -> list[str]:
    if not state.findings:
        return ["DATA-QUALITY FINDINGS: none established yet"]
    header = "facts established so far; decide from the task whether each needs handling"
    if not getattr(state, "data_handling_instruction", True):  # round-5 ablation: no instruction, only the facts
        header = "facts established so far"
    lines = [f"DATA-QUALITY FINDINGS ({header}):"]
    for finding in state.findings[:_MAX_FINDINGS_SHOWN]:
        where = f" {finding.column}:" if finding.column else ""
        lines.append(f"  - [{finding.source}, step {finding.step}] {finding.kind}{where} {finding.description}")
    if len(state.findings) > _MAX_FINDINGS_SHOWN:
        lines.append(f"  ... and {len(state.findings) - _MAX_FINDINGS_SHOWN} more")
    return lines


def _actions_section(state: "AnalysisState") -> list[str]:
    if not state.completed_actions:
        return ["COMPLETED ACTIONS: none yet"]
    lines = [f"COMPLETED ACTIONS ({len(state.completed_actions)}):"]
    for action in state.completed_actions:
        lines.extend(_action_lines(action))
    return lines


def _action_lines(action: "CompletedAction") -> list[str]:
    verification = f" | verification: {action.verification}" if action.verification else ""
    lines = [f"  [step {action.step}] {action.tool}({_arguments_text(action.arguments)}) -> {action.status}{verification}"]
    if action.subtask:
        lines.append(f"      purpose: {action.subtask}")
    result_lines = (action.result_view or "(no output)").splitlines() or ["(no output)"]
    lines.append(f"      result: {result_lines[0]}")
    lines.extend(f"              {line}" for line in result_lines[1:])
    if action.verification_reason and action.verification in _REASON_PREFIX:
        lines.append(f"      {_REASON_PREFIX[action.verification]}: {action.verification_reason}")
    if action.interpretation:
        lines.append(f"      your interpretation: {action.interpretation}")
    return lines


# Shown under an action whose check did not plainly pass. Only FAIL means the
# result was shown to be wrong in some way.
_REASON_PREFIX = {
    "FAIL": "verification failed because",
    "UNSTABLE": "the result is unstable (not a failure)",
    "UNABLE_TO_CHECK": "one check could not be done (this says nothing about the result)",
    "PASS_DISCLOSED": "passed with a stated choice",
}


def _verification_line(state: "AnalysisState") -> str:
    status = state.verification_status()
    text = f"VERIFICATION STATUS: last step check={status['last_step_check']}, step checks={status['n_step_checks']}"
    if status["open_failures"]:
        open_ = "; ".join(
            f"step {f['step']} {f['method']}{' (unstable)' if f.get('outcome') == 'unstable' else ''}: {f['reason']}"
            for f in status["open_failures"]
        )
        text += f", OPEN FAILURES (not yet redone successfully): {open_}"
    else:
        text += ", no open failures"
    if status["rejected_final_answers"]:
        text += f", rejected final answers={status['rejected_final_answers']}"
    return text


def _arguments_text(arguments: dict[str, Any]) -> str:
    parts = []
    for key, value in arguments.items():
        rendered = repr(value) if isinstance(value, str) else json.dumps(value, default=str)
        parts.append(f"{key}={rendered}")
    return truncate(", ".join(parts), _MAX_ARGUMENT_CHARS)
