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
    rejected = [a for a in state.answer_attempts if a.verified is False]
    if rejected:
        lines.append(f"REJECTED FINAL ANSWER (failed verification): {rejected[-1].answer!r}")
    if state.failures:
        lines.append(f"FAILURES: {state.failures}")

    lines.append("")
    lines.append(_verification_line(state))
    if state.revisions:
        revision = state.revisions[-1]
        lines.append(f"LAST REVISION: action={revision.action} should_retry={revision.should_retry} ({revision.trigger_reason})")
    if state.unresolved_questions:
        lines.append(f"UNRESOLVED QUESTIONS: {state.unresolved_questions}")
    return "\n".join(lines)


def _findings_section(state: "AnalysisState") -> list[str]:
    if not state.findings:
        return ["DATA-QUALITY FINDINGS: none established yet"]
    lines = ["DATA-QUALITY FINDINGS (facts established so far; decide from the task whether each needs handling):"]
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
    if action.verification == "FAIL" and action.verification_reason:
        lines.append(f"      verification failed because: {action.verification_reason}")
    if action.interpretation:
        lines.append(f"      your interpretation: {action.interpretation}")
    return lines


def _verification_line(state: "AnalysisState") -> str:
    status = state.verification_status()
    text = f"VERIFICATION STATUS: last step check={status['last_step_check']}, step checks={status['n_step_checks']}"
    if status["open_failures"]:
        open_ = "; ".join(f"step {f['step']} {f['method']}: {f['reason']}" for f in status["open_failures"])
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
