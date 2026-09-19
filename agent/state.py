"""``AnalysisState``: the evolving internal state of one agent trajectory.

CLAUDE.md section 6 requires an explicit state object carrying the
original task, dataset information, current objective, previous
observations, intermediate results, selected tools, tool results,
failures, verification results, unresolved questions, and anything else
relevant to future decisions. Every tool-selection decision depends on
this object, and it is updated after every tool execution and every
verification (sections 6-10).

This module intentionally contains no LLM calls and no tool-execution
logic -- it is pure state and bookkeeping so it can be unit tested in
isolation.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import pandas as pd

from agent.events import AgentEvent, EventType
from tools.base import ToolStatus, compact_json

_step_counter = itertools.count(1)

# DECISION[D3]: how many characters of each observation's structured data the
# LLM gets to see when choosing the next action / writing the answer. Larger
# = the model can read more of each result but prompts (cost) grow.
MAX_OBSERVATION_DATA_CHARS = 800


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Observation:
    """What happened when a tool was executed, in structured form."""

    step: int
    tool_name: str
    tool_input: dict[str, Any]
    status: ToolStatus
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    latency_ms: float | None = None
    timestamp: str = field(default_factory=_now)
    view: str = ""
    """Compact text of the result exactly as shown to the LLM (see
    ``Tool.describe_result``); empty for observations recorded without one."""


@dataclass
class ToolSelectionRecord:
    """The tool chosen at a decision point and why (CLAUDE.md section 7)."""

    step: int
    selected_tool: str
    reason: str
    candidate_tools: list[str] = field(default_factory=list)
    arguments: dict[str, Any] = field(default_factory=dict)
    relevance: float | None = None
    expected_reliability: float | None = None
    estimated_cost: float | None = None
    confidence: float | None = None
    timestamp: str = field(default_factory=_now)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    """The LLM's evaluation of every candidate tool at this decision:
    ``tool``, ``relevance``, ``expected_reliability``, ``estimated_cost``,
    ``rationale`` plus the static priors (``prior_expected_reliability``,
    ``prior_estimated_cost``) for comparison. Empty if the model gave none."""
    next_objective: str = ""
    """What the model says this action is meant to achieve."""


@dataclass
class VerificationResult:
    """Structured verifier output (CLAUDE.md section 9)."""

    passed: bool
    reason: str
    method: str
    evidence: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    """Reliability estimate in [0, 1], only set when it can be genuinely
    derived (e.g. from a recomputation's relative error) -- never
    fabricated. ``None`` means "not estimated"."""
    step: int = 0
    timestamp: str = field(default_factory=_now)
    scope: str = "step"
    """``"step"`` for a check of one tool observation, ``"final"`` for a
    check of a candidate final answer."""

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"


@dataclass
class AnswerAttempt:
    """One candidate final answer and how it fared in verification.

    Keeping every attempt (not only the last) is what lets evaluation
    measure recovery (first attempt wrong -> last attempt right) and
    verification effectiveness (was a wrong attempt flagged?) exactly.
    """

    step: int
    answer: str
    verified: bool | None
    """``True``/``False`` = verification passed/failed; ``None`` = not verified
    (verification disabled, or the answer was a max-steps best effort)."""
    verification_reason: str = ""
    accepted: bool = True
    timestamp: str = field(default_factory=_now)
    origin: str = "selector"
    """``"selector"`` if the model proposed it as a decision at ``step``;
    ``"max_steps"`` for the best-effort answer synthesized after the step
    budget ran out (it belongs to no decision, though it shares the last step number)."""


@dataclass
class RevisionRecord:
    """One adaptive-revision decision taken after a verification failure
    (CLAUDE.md section 10)."""

    step: int
    trigger_reason: str
    action: str
    should_retry: bool
    details: str = ""
    timestamp: str = field(default_factory=_now)


@dataclass
class CompletedAction:
    """One executed action as the state remembers it: what was done, what it
    returned (as the model saw it), whether it verified, and what the model
    concluded from it. This -- not the raw log -- is what later decisions
    are made from."""

    step: int
    tool: str
    arguments: dict[str, Any]
    subtask: str
    status: str
    """``"success"`` or ``"error"``."""
    result_view: str
    verification: str | None = None
    """``"PASS"``/``"FAIL"`` once the step is verified; ``None`` before that
    or when verification is disabled."""
    verification_reason: str = ""
    interpretation: str = ""
    """The model's own reading of this result, given with its next decision."""
    timestamp: str = field(default_factory=_now)

    @property
    def failed(self) -> bool:
        return self.status == "error" or self.verification == "FAIL"


@dataclass
class DataQualityFinding:
    """A data-quality fact the analysis has established (missing values,
    duplicates, text in a numeric column, outliers, ...) and where it came
    from. Later steps decide from these whether the data needs cleaning."""

    step: int
    kind: str
    description: str
    column: str | None = None
    count: int | None = None
    source: str = "inspection"
    """``"inspection"`` (data_inspection output), ``"verification"`` (a check
    failed because of it) or ``"llm"`` (reported by the model)."""


@dataclass
class AnalysisState:
    """Evolving state of a single agent trajectory on one task.

    **This is the agent's working memory, not its step log.** The step log
    (what happened, in order) is derived from it for display by
    ``agent/trajectory.py``; this object is what each next decision is made
    *from*. The LLM keeps no state of its own between calls: before every
    decision the backend renders this object to text (``state_view.py``),
    the model answers with the next action, the executor runs it, and the
    result is folded back in here.

    Beyond the trajectory log (observations, selections, verifications,
    events) it holds the *analysis state* the next decision is made from:
    the objective and current subtask, completed actions with their
    results, established data-quality findings, open failures, and the
    verification status. ``summary_for_llm`` renders exactly that."""

    task: str
    dataframe: pd.DataFrame
    dataset_info: dict[str, Any] = field(default_factory=dict)
    current_objective: str = ""
    current_subtask: str = ""
    """What the most recent action was meant to achieve (from the model)."""
    subtask_history: list[dict[str, Any]] = field(default_factory=list)
    completed_actions: list[CompletedAction] = field(default_factory=list)
    findings: list[DataQualityFinding] = field(default_factory=list)

    observations: list[Observation] = field(default_factory=list)
    tool_selections: list[ToolSelectionRecord] = field(default_factory=list)
    verifications: list[VerificationResult] = field(default_factory=list)
    revisions: list[RevisionRecord] = field(default_factory=list)
    events: list[AgentEvent] = field(default_factory=list)
    answer_attempts: list[AnswerAttempt] = field(default_factory=list)

    expected_output: str = ""
    candidate_operations: list[str] = field(default_factory=list)
    """Hints from task understanding -- not a plan; tool choice stays dynamic."""

    intermediate_results: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)

    step_count: int = 0
    revision_count: int = 0
    final_answer: str | None = None
    llm_usage: dict[str, Any] = field(default_factory=dict)

    # ---- mutation helpers -------------------------------------------------

    def next_step(self) -> int:
        self.step_count += 1
        return self.step_count

    def add_event(
        self,
        event_type: EventType,
        tool: str | None = None,
        action: str | None = None,
        reason: str | None = None,
        observation: dict[str, Any] | None = None,
        verification: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentEvent:
        event = AgentEvent(
            event_type=event_type,
            step=self.step_count,
            tool=tool,
            action=action,
            reason=reason,
            observation=observation,
            verification=verification,
            metadata=metadata or {},
        )
        self.events.append(event)
        return event

    def record_tool_selection(
        self,
        selected_tool: str,
        reason: str,
        candidate_tools: list[str] | None = None,
        arguments: dict[str, Any] | None = None,
        relevance: float | None = None,
        expected_reliability: float | None = None,
        estimated_cost: float | None = None,
        confidence: float | None = None,
        candidates: list[dict[str, Any]] | None = None,
        next_objective: str = "",
    ) -> ToolSelectionRecord:
        record = ToolSelectionRecord(
            step=self.step_count,
            selected_tool=selected_tool,
            reason=reason,
            candidate_tools=candidate_tools or [],
            arguments=arguments or {},
            relevance=relevance,
            expected_reliability=expected_reliability,
            estimated_cost=estimated_cost,
            confidence=confidence,
            candidates=candidates or [],
            next_objective=next_objective,
        )
        self.tool_selections.append(record)
        return record

    def record_observation(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        result: "ToolResultLike",
        latency_ms: float | None = None,
        view: str = "",
    ) -> Observation:
        """Fold a tool result into the state: the observation, the completed
        action the next decision is made from, and the key result."""
        view = view or (f"ERROR: {result.error}" if result.status is ToolStatus.ERROR else compact_json(result.data, MAX_OBSERVATION_DATA_CHARS))
        obs = Observation(
            step=self.step_count,
            tool_name=tool_name,
            tool_input=tool_input,
            status=result.status,
            summary=result.summary,
            data=result.data,
            artifacts=result.artifacts,
            error=result.error,
            latency_ms=latency_ms,
            view=view,
        )
        self.observations.append(obs)
        self.completed_actions.append(
            CompletedAction(
                step=self.step_count,
                tool=tool_name,
                arguments=tool_input,
                subtask=self.current_subtask,
                status=result.status.value,
                result_view=view,
            )
        )
        if result.status is ToolStatus.ERROR:
            self.failures.append(f"step {self.step_count} ({tool_name}): {result.error}")
        else:
            self.intermediate_results[f"step_{self.step_count}_{tool_name}"] = result.data
        return obs

    def set_subtask(self, subtask: str, step: int | None = None) -> None:
        """Record what the next action is meant to achieve (model-provided)."""
        subtask = subtask.strip()
        if not subtask:
            return
        self.current_subtask = subtask
        self.subtask_history.append({"step": step if step is not None else self.step_count, "subtask": subtask})

    def annotate_last_action(self, interpretation: str) -> None:
        """Attach the model's reading of the latest result to its action."""
        interpretation = interpretation.strip()
        if interpretation and self.completed_actions and not self.completed_actions[-1].interpretation:
            self.completed_actions[-1].interpretation = interpretation

    def add_finding(
        self,
        kind: str,
        description: str,
        column: str | None = None,
        count: int | None = None,
        source: str = "inspection",
    ) -> DataQualityFinding | None:
        """Add a data-quality finding unless the same fact is already known."""
        if any(
            (f.kind, f.column, f.count, f.description) == (kind, column, count, description) for f in self.findings
        ):
            return None
        finding = DataQualityFinding(
            step=self.step_count, kind=kind, description=description, column=column, count=count, source=source
        )
        self.findings.append(finding)
        return finding

    def failed_actions(self) -> list[CompletedAction]:
        """Actions that errored or failed verification (earlier attempts a
        new decision should not repeat unchanged)."""
        return [a for a in self.completed_actions if a.failed]

    def verification_status(self) -> dict[str, Any]:
        """Where verification stands: how the latest step check went, which
        failed step checks have not been followed by a passing one, and how
        many candidate final answers were rejected."""
        step_checks = [v for v in self.verifications if v.scope == "step"]
        open_failures = []
        for index, check in enumerate(step_checks):
            if not check.passed and not any(later.passed for later in step_checks[index + 1 :]):
                open_failures.append({"step": check.step, "method": check.method, "reason": check.reason})
        return {
            "last_step_check": (step_checks[-1].status if step_checks else "none"),
            "n_step_checks": len(step_checks),
            "open_failures": open_failures,
            "rejected_final_answers": sum(1 for a in self.answer_attempts if a.verified is False),
        }

    def record_verification(
        self,
        passed: bool,
        reason: str,
        method: str,
        evidence: dict[str, Any] | None = None,
        confidence: float | None = None,
        scope: str = "step",
    ) -> VerificationResult:
        record = VerificationResult(
            passed=passed,
            reason=reason,
            method=method,
            evidence=evidence or {},
            confidence=confidence,
            step=self.step_count,
            scope=scope,
        )
        self.verifications.append(record)
        if not passed:
            label = "final-answer verification" if scope == "final" else "verification"
            self.failures.append(f"step {self.step_count} {label}: {reason}")
        if scope == "step" and self.completed_actions and self.completed_actions[-1].step == self.step_count:
            self.completed_actions[-1].verification = record.status
            self.completed_actions[-1].verification_reason = reason
        return record

    def record_answer_attempt(
        self,
        answer: str,
        verified: bool | None,
        verification_reason: str = "",
        accepted: bool = True,
        origin: str = "selector",
    ) -> AnswerAttempt:
        attempt = AnswerAttempt(
            step=self.step_count,
            answer=answer,
            verified=verified,
            verification_reason=verification_reason,
            accepted=accepted,
            origin=origin,
        )
        self.answer_attempts.append(attempt)
        return attempt

    def record_revision(
        self, trigger_reason: str, action: str, should_retry: bool, details: str = ""
    ) -> RevisionRecord:
        self.revision_count += 1
        record = RevisionRecord(
            step=self.step_count,
            trigger_reason=trigger_reason,
            action=action,
            should_retry=should_retry,
            details=details,
        )
        self.revisions.append(record)
        return record

    # ---- read helpers -------------------------------------------------

    @property
    def last_observation(self) -> Observation | None:
        return self.observations[-1] if self.observations else None

    @property
    def last_verification(self) -> VerificationResult | None:
        return self.verifications[-1] if self.verifications else None

    @property
    def last_tool_selection(self) -> ToolSelectionRecord | None:
        return self.tool_selections[-1] if self.tool_selections else None

    def summary_for_llm(self) -> str:
        """The current analysis state, rendered for the LLM that decides the
        next action (see ``agent/state_view.py``)."""
        from agent.state_view import render_state_for_llm

        return render_state_for_llm(self)

    def cost(self) -> dict[str, Any]:
        """Execution cost of this trajectory (CLAUDE.md section 14)."""
        return {
            "steps": self.step_count,
            "tool_calls": len(self.observations),
            "revisions": self.revision_count,
            "tool_latency_ms": sum(o.latency_ms or 0.0 for o in self.observations),
            "llm": dict(self.llm_usage),
        }

    def to_log_dict(self) -> dict[str, Any]:
        """JSON-serializable trajectory log for reproducibility
        (CLAUDE.md section 16) and for the API/frontend. Excludes the raw
        dataframe."""
        return {
            "task": self.task,
            "dataset_info": self.dataset_info,
            "current_objective": self.current_objective,
            "current_subtask": self.current_subtask,
            "subtask_history": self.subtask_history,
            "completed_actions": [asdict(a) for a in self.completed_actions],
            "findings": [asdict(f) for f in self.findings],
            "verification_status": self.verification_status(),
            "tool_selections": [asdict(r) for r in self.tool_selections],
            "observations": [_asdict_observation(o) for o in self.observations],
            "verifications": [_asdict_verification(v) for v in self.verifications],
            "revisions": [asdict(r) for r in self.revisions],
            "answer_attempts": [asdict(a) for a in self.answer_attempts],
            "expected_output": self.expected_output,
            "candidate_operations": self.candidate_operations,
            "cost": self.cost(),
            "events": [e.to_dict() for e in self.events],
            "intermediate_results": self.intermediate_results,
            "failures": self.failures,
            "unresolved_questions": self.unresolved_questions,
            "step_count": self.step_count,
            "revision_count": self.revision_count,
            "final_answer": self.final_answer,
        }


def _asdict_observation(obs: Observation) -> dict[str, Any]:
    d = asdict(obs)
    d["status"] = obs.status.value
    return d


def _asdict_verification(v: VerificationResult) -> dict[str, Any]:
    d = asdict(v)
    d["status"] = v.status
    return d


# Typing helper: anything shaped like tools.base.ToolResult (avoids a hard
# import-time dependency from agent -> tools for this narrow use).
class ToolResultLike(Protocol):
    status: ToolStatus
    summary: str
    data: dict[str, Any]
    artifacts: list[str]
    error: str | None
