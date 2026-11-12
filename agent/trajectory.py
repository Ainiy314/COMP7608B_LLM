"""A user-facing view of one agent run: the **step trajectory**.

Two different things describe a run, and this module keeps them apart:

* ``AnalysisState`` is the agent's *working memory*: what every next decision
  is made from (objective, findings, completed actions with their results,
  failures, verification status). ``analysis_state_snapshot`` exports it.
* The **trajectory** is the *execution record*: what the agent did, in order.
  ``build_trajectory`` derives it.

The trajectory is not a second logging system. It is computed, after the
run, from records ``AnalysisState`` already holds (tool selections,
observations, verifications, revisions, answer attempts, and the internal
event log), and it adds no state of its own. The internal events stay as
they are; here they are *aggregated* into steps a person can follow:

    Task understanding
    Step 1  tool action   (selection -> execution -> observation -> state update -> verification)
    Step 2  tool action
    Step 3  final answer  (proposed answer -> verification -> accepted or rejected)

One step = one agent decision and its consequences, so a rejected final
answer is a step of its own, followed by the steps the agent took next.
Everything shown comes from what really happened; missing information (a
fixed-policy run has no candidate evaluation) stays missing rather than
being invented.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from agent.events import AgentEvent, EventType
from agent.state import AnalysisState, AnswerAttempt, CompletedAction, Observation, ToolSelectionRecord
from tools.base import ToolStatus

STEP_TYPES = ("task_understanding", "tool_action", "final_answer")
STEP_STATUSES = (
    "completed",  # the step did what it set out to do (and verified, if verification is on)
    "failed",  # the tool itself returned an error
    "verification_failed",  # the tool ran, but its result failed verification
    "unstable",  # the tool ran; the result depends on an unstated data-handling choice (not a failure)
    "not_checked",  # the tool ran; a check could not be carried out
    "rejected",  # a proposed final answer failed verification and was not returned
    "accepted_with_warning",  # an answer was returned although verification failed / was skipped
)

_TOOL_TITLES = {
    "data_inspection": "Data Inspection",
    "python_analysis": "Python Analysis",
    "sql_analysis": "SQL Analysis",
    "statistical_analysis": "Statistical Analysis",
    "visualization": "Visualization",
    "verification": "Verification",
}

# Internal event -> the step-level vocabulary a reader sees.
_EVENT_KIND = {
    EventType.TASK_STARTED: "task_understanding",
    EventType.TASK_UNDERSTOOD: "task_understanding",
    EventType.TOOL_SELECTED: "tool_selection",
    EventType.TOOL_STARTED: "tool_execution",
    EventType.TOOL_COMPLETED: "observation",
    EventType.STATE_UPDATED: "state_update",
    EventType.VERIFICATION_STARTED: "verification",
    EventType.VERIFICATION_COMPLETED: "verification",
    EventType.REVISION_STARTED: "revision",
    EventType.DATA_ROLLED_BACK: "state_update",
    EventType.FINAL_RESULT: "final_answer",
}

ArtifactUrl = Callable[[str], str]


@dataclass
class TrajectoryStep:
    step_id: str
    step_index: int
    """What the user reads as "Step N". 0 is task understanding."""
    step_type: str
    title: str
    status: str
    tool_name: str | None = None
    objective: str = ""
    """The run's overall objective as understood from the task."""
    subtask: str = ""
    """What this step was meant to achieve, in the model's words (may be empty)."""
    selection: dict[str, Any] | None = None
    """The decision: chosen tool, the model's reason and confidence, its
    evaluation of every candidate tool (with static priors alongside)."""
    arguments: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    """Tool status, the compact result the model read, error, the model's
    interpretation of the result, artifact URLs, latency."""
    state_update: dict[str, Any] | None = None
    """How the observation changed the analysis state (new findings, what was
    recorded). The state itself is exported separately."""
    verification: dict[str, Any] | None = None
    revision: dict[str, Any] | None = None
    answer: dict[str, Any] | None = None
    understanding: dict[str, Any] | None = None
    error: str | None = None
    timestamp: str | None = None
    latency_ms: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    """The internal events of this step, in order."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_trajectory(state: AnalysisState, artifact_url: ArtifactUrl | None = None) -> list[TrajectoryStep]:
    """The run's steps, in order. Returns ``[]`` for a state with no record of
    understanding, decisions, or answers."""
    to_url = artifact_url or (lambda path: path)
    events_by_step: dict[int, list[AgentEvent]] = defaultdict(list)
    for event in state.events:
        events_by_step[event.step].append(event)

    steps: list[TrajectoryStep] = []
    understanding = _understanding_step(state, events_by_step.get(0, []))
    if understanding:
        steps.append(understanding)

    fallback = next((a for a in state.answer_attempts if a.origin == "max_steps"), None)
    if fallback is not None:  # its FINAL_RESULT event is stamped with the last decision's step number
        _detach_last_final_event(events_by_step, fallback.step)

    selections = list(state.tool_selections)
    chosen = {s.step for s in selections}
    for obs in state.observations:  # steps the system ran itself (round 4, C: initiated_by=review)
        if obs.step not in chosen:
            selections.append(_system_selection(obs))
    for selection in sorted(selections, key=lambda s: s.step):
        if selection.selected_tool == "(none)":
            steps.append(_final_answer_step(state, selection, events_by_step.get(selection.step, [])))
        else:
            steps.append(_tool_step(state, selection, events_by_step.get(selection.step, []), to_url))

    if fallback is not None:
        steps.append(_fallback_answer_step(state, fallback))
    return steps


def analysis_state_snapshot(state: AnalysisState, artifact_url: ArtifactUrl | None = None) -> dict[str, Any]:
    """The agent's working memory at the end of the run, for display.

    Contains what decisions were made *from*. It deliberately omits the
    rendered prompt: it exports the state, not the text sent to the model.
    """
    to_url = artifact_url or (lambda path: path)
    status = state.verification_status()
    return {
        "original_task": state.task,
        "current_objective": state.current_objective,
        "expected_output": state.expected_output,
        "current_subtask": state.current_subtask,
        "subtask_history": list(state.subtask_history),
        "candidate_operations": list(state.candidate_operations),
        "dataset": dict(state.dataset_info),
        "data_quality_findings": [asdict(f) for f in state.findings],
        "completed_actions": [_action_dict(a) for a in state.completed_actions],
        "failed_actions": [_action_dict(a) for a in state.failed_actions()],
        "verification_status": status,
        "revision_history": [asdict(r) for r in state.revisions],
        "unresolved_questions": list(state.unresolved_questions),
        "failures": list(state.failures),
        "intermediate_result_keys": list(state.intermediate_results),
        "artifacts": [to_url(p) for o in state.observations for p in o.artifacts],
        "counts": {
            "steps": state.step_count,
            "tool_calls": len(state.observations),
            "revisions": state.revision_count,
            "tool_error_retries": state.tool_error_retries,
            "check_revisions": state.check_revisions,
            "findings": len(state.findings),
        },
    }


def final_answer_summary(state: AnalysisState) -> dict[str, Any]:
    """The returned answer, whether it verified, and how many were rejected first."""
    accepted = next((a for a in reversed(state.answer_attempts) if a.accepted), None)
    return {
        "text": state.final_answer,
        "verified": accepted.verified if accepted else None,
        "outcome": accepted.outcome if accepted else None,
        "provenance": dict(accepted.provenance) if accepted else {},
        "declaration": dict(accepted.declaration) if accepted else {},
        "verification_reason": accepted.verification_reason if accepted else "",
        "origin": accepted.origin if accepted else None,
        "reliability": state.reliability,
        "review_note": state.review_note,
        "candidate_review": state.candidate_review,
        "n_attempts": len(state.answer_attempts),
        "n_rejected": sum(1 for a in state.answer_attempts if not a.accepted),
    }


# ---- step builders --------------------------------------------------------------------------------


_SYSTEM_REASON = "run by the system at the pre-answer review (not chosen by the agent)"


def _system_selection(obs: Observation) -> ToolSelectionRecord:
    """A stand-in selection for a step the agent did not choose, so the step
    is shown in order with its observation. Marked by its reason and by
    ``initiated_by`` in the arguments."""
    return ToolSelectionRecord(
        step=obs.step,
        selected_tool=obs.tool_name,
        reason=_SYSTEM_REASON,
        arguments=dict(obs.tool_input),
        timestamp=obs.timestamp,
        next_objective=_system_objective(obs),
    )


def _system_objective(obs: Observation) -> str:
    args = obs.tool_input or {}
    if obs.tool_name == "verification" and args.get("mode") == "sensitivity":
        treatment = (obs.data or {}).get("treatment") or args.get("treatment")
        return f"Pre-answer review: re-run step {args.get('step')} with {treatment} to see whether the answer depends on it"
    return "Pre-answer review: a check run by the system"


def _understanding_step(state: AnalysisState, events: list[AgentEvent]) -> TrajectoryStep | None:
    understood = next((e for e in events if e.event_type is EventType.TASK_UNDERSTOOD), None)
    if understood is None:
        return None
    meta = understood.metadata
    return TrajectoryStep(
        step_id="step-0",
        step_index=0,
        step_type="task_understanding",
        title="Task Understanding",
        status="completed",
        objective=state.current_objective,
        understanding={
            "task": state.task,
            "objective": understood.reason or state.current_objective,
            "expected_output": meta.get("expected_output", ""),
            "candidate_operations": meta.get("candidate_operations", []),
            "ambiguities": meta.get("ambiguities", []),
            "llm_used": meta.get("llm_used", False),
            "fallback": meta.get("fallback", False),
            "fallback_reason": meta.get("fallback_reason", ""),
        },
        timestamp=understood.timestamp,
        events=[_event_dict(e) for e in events],
    )


def _tool_step(
    state: AnalysisState, selection: ToolSelectionRecord, events: list[AgentEvent], to_url: ArtifactUrl
) -> TrajectoryStep:
    n = selection.step
    observation = next((o for o in state.observations if o.step == n), None)
    action = next((a for a in state.completed_actions if a.step == n), None)
    verification = next((v for v in reversed(state.verifications) if v.step == n and v.scope == "step"), None)
    revision = next((r for r in reversed(state.revisions) if r.step == n), None)

    step = TrajectoryStep(
        step_id=f"step-{n}",
        step_index=n,
        step_type="tool_action",
        title=_TOOL_TITLES.get(selection.selected_tool, selection.selected_tool),
        status=_tool_status(observation, verification.outcome if verification else None),
        tool_name=selection.selected_tool,
        objective=state.current_objective,
        subtask=selection.next_objective or (action.subtask if action else ""),
        selection=_selection_dict(selection),
        arguments=dict(selection.arguments),
        timestamp=selection.timestamp,
        events=[_event_dict(e) for e in events],
    )
    if observation is not None:
        step.observation = _observation_dict(observation, action, to_url)
        step.error = observation.error
        step.latency_ms = observation.latency_ms
        step.state_update = _state_update_dict(state, n, observation, action)
    if verification is not None:
        step.verification = _verification_dict(verification)
    if revision is not None:
        step.revision = asdict(revision)
    return step


def _final_answer_step(state: AnalysisState, selection: ToolSelectionRecord, events: list[AgentEvent]) -> TrajectoryStep:
    n = selection.step
    attempt = next(
        (a for a in reversed(state.answer_attempts) if a.step == n and a.origin in ("selector", "review", "candidate_review")),
        None,
    )
    verification = next((v for v in reversed(state.verifications) if v.step == n and v.scope == "final"), None)
    revision = next((r for r in reversed(state.revisions) if r.step == n), None)

    return TrajectoryStep(
        step_id=f"step-{n}",
        step_index=n,
        step_type="final_answer",
        title="Final Answer",
        status=_answer_status(attempt),
        objective=state.current_objective,
        selection=_selection_dict(selection),
        answer=_answer_dict(attempt) if attempt else None,
        verification=(
            {**_verification_dict(verification), "blocking": state.answer_checks_blocking} if verification else None
        ),
        revision=asdict(revision) if revision else None,
        state_update=_state_update_dict(state, n, None, None),
        timestamp=selection.timestamp,
        events=[_event_dict(e) for e in events],
    )


def _fallback_answer_step(state: AnalysisState, attempt: AnswerAttempt) -> TrajectoryStep:
    index = max((s.step for s in state.tool_selections), default=0) + 1
    fallback_events = [e for e in state.events if e.event_type is EventType.FINAL_RESULT and e.reason == attempt.answer]
    return TrajectoryStep(
        step_id=f"step-{index}",
        step_index=index,
        step_type="final_answer",
        title="Final Answer",
        status="accepted_with_warning",
        objective=state.current_objective,
        answer=_answer_dict(attempt),
        timestamp=attempt.timestamp,
        events=[_event_dict(e) for e in fallback_events[-1:]],
    )


# ---- pieces --------------------------------------------------------------------------------------


_STATUS_BY_OUTCOME = {"failure": "verification_failed", "unstable": "unstable", "unable_to_check": "not_checked"}


def _tool_status(observation: Observation | None, outcome: str | None) -> str:
    if observation is None or observation.status is ToolStatus.ERROR:
        return "failed"
    return _STATUS_BY_OUTCOME.get(outcome or "", "completed")


def _answer_status(attempt: AnswerAttempt | None) -> str:
    if attempt is None:
        return "completed"
    if not attempt.accepted:
        return "rejected"
    return "accepted_with_warning" if attempt.outcome in ("failure", "unstable") else "completed"


def _selection_dict(selection: ToolSelectionRecord) -> dict[str, Any]:
    return {
        "selected_tool": selection.selected_tool,
        "reason": selection.reason,
        "confidence": selection.confidence,
        "relevance": selection.relevance,
        "expected_reliability": selection.expected_reliability,
        "estimated_cost": selection.estimated_cost,
        "next_objective": selection.next_objective,
        "initiated_by": "system" if selection.reason == _SYSTEM_REASON else "agent",
        "candidate_tools": list(selection.candidate_tools),
        "candidates": [dict(c) for c in selection.candidates],
    }


def _observation_dict(observation: Observation, action: CompletedAction | None, to_url: ArtifactUrl) -> dict[str, Any]:
    return {
        "status": observation.status.value,
        "summary": observation.summary,
        "view": observation.view,
        "error": observation.error,
        "interpretation": action.interpretation if action else "",
        "artifacts": [to_url(p) for p in observation.artifacts],
        "latency_ms": observation.latency_ms,
        "timestamp": observation.timestamp,
    }


def _state_update_dict(
    state: AnalysisState, step: int, observation: Observation | None, action: CompletedAction | None
) -> dict[str, Any]:
    findings = [asdict(f) for f in state.findings if f.step == step]
    key = f"step_{step}_{observation.tool_name}" if observation else None
    return {
        "new_findings": findings,
        "action_recorded": (
            {"tool": action.tool, "status": action.status, "verification": action.verification} if action else None
        ),
        "intermediate_result_key": key if key in state.intermediate_results else None,
        "working_dataset_rolled_back": any(
            c["step"] == step and c.get("rolled_back") for c in state.working_frame_changes
        ),
        "subtask": action.subtask if action else state.current_subtask,
    }


def _verification_dict(verification) -> dict[str, Any]:
    return {
        "status": verification.status,
        "outcome": verification.outcome,
        "issues": [dict(i) for i in verification.issues],
        "passed": verification.passed,
        "method": verification.method,
        "reason": verification.reason,
        "confidence": verification.confidence,
        "scope": verification.scope,
        "evidence": verification.evidence,
    }


def _answer_dict(attempt: AnswerAttempt) -> dict[str, Any]:
    note = ""
    if attempt.origin == "max_steps":
        note = "The step budget ran out; this is a best-effort answer and was not verified."
    elif attempt.origin == "review":
        note = "Held once at the pre-answer review: the facts below were shown to the agent, which then decided."
    elif attempt.origin == "candidate_review":
        note = "Held once: the independent reviewer chose the other candidate result; the agent then decided."
    return {
        "text": attempt.answer,
        "outcome": attempt.outcome,
        "provenance": dict(attempt.provenance),
        "declaration": dict(attempt.declaration),
        "verified": attempt.verified,
        "accepted": attempt.accepted,
        "verification_reason": attempt.verification_reason,
        "origin": attempt.origin,
        "note": note,
    }


def _action_dict(action: CompletedAction) -> dict[str, Any]:
    return asdict(action) | {"failed": action.failed}


def _event_dict(event: AgentEvent) -> dict[str, Any]:
    return {
        "kind": _EVENT_KIND[event.event_type],
        "source_event": event.event_type.value,
        "label": _event_label(event),
        "timestamp": event.timestamp,
    }


def _event_label(event: AgentEvent) -> str:
    kind, tool, meta = event.event_type, event.tool, event.metadata
    if kind is EventType.TASK_STARTED:
        return "task received"
    if kind is EventType.TASK_UNDERSTOOD:
        return "task understood" + (" (fell back to the raw task)" if meta.get("fallback") else "")
    if kind is EventType.TOOL_SELECTED:
        return f"selected {tool}" if tool else "proposed a final answer"
    if kind is EventType.TOOL_STARTED:
        return f"{tool} started"
    if kind is EventType.TOOL_COMPLETED:
        obs = event.observation or {}
        return f"{tool} {obs.get('status', 'finished')}"
    if kind is EventType.STATE_UPDATED:
        n = len(meta.get("new_findings", []))
        origin = " (from verification)" if meta.get("from") == "verification" else ""
        return f"analysis state updated: {n} new finding(s){origin}"
    if kind is EventType.VERIFICATION_STARTED:
        return "verification started"
    if kind is EventType.VERIFICATION_COMPLETED:
        v = event.verification or {}
        return f"verification {v.get('status', '?')} ({v.get('method', '?')})"
    if kind is EventType.REVISION_STARTED:
        return f"revision: {event.action}"
    if kind is EventType.DATA_ROLLED_BACK:
        return "working dataset change undone (the step failed its check)"
    return "final answer recorded"


def _detach_last_final_event(events_by_step: dict[int, list[AgentEvent]], step: int) -> None:
    """Remove the max-steps fallback's FINAL_RESULT event from the last
    decision's step, where it was stamped, so it is shown on its own step."""
    events = events_by_step.get(step, [])
    for index in range(len(events) - 1, -1, -1):
        if events[index].event_type is EventType.FINAL_RESULT:
            del events[index]
            return
