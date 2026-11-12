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


# ---- check outcomes (RELIABILITY.md section 5) ---------------------------------------------------
# Every check ends in exactly one of these. Only code assigns them.
OUTCOME_FAILURE = "failure"
"""Executable evidence that a check did not hold: the tool raised, a value is
illegal, two computations of the same quantity differ."""
OUTCOME_UNSTABLE = "unstable"
"""The result can be computed but depends on a data-handling choice nobody
stated (or a method precondition does not hold). Not a failure."""
OUTCOME_UNABLE = "unable_to_check"
"""The check could not be carried out (a re-run raised, two results could not
be compared). Says nothing about whether the result is right."""
OUTCOME_PASS_DISCLOSED = "pass_disclosed"
"""The result depends on a choice and the call states that choice; both values
are in the evidence. Not a claim that the choice is the right one."""
OUTCOME_PASS = "pass"
"""The checks that ran found none of the problems they look for. Not a claim
that the answer is correct."""

OUTCOMES_WORST_FIRST = (OUTCOME_FAILURE, OUTCOME_UNSTABLE, OUTCOME_UNABLE, OUTCOME_PASS_DISCLOSED, OUTCOME_PASS)
OUTCOME_STATUS = {
    OUTCOME_FAILURE: "FAIL",
    OUTCOME_UNSTABLE: "UNSTABLE",
    OUTCOME_UNABLE: "UNABLE_TO_CHECK",
    OUTCOME_PASS_DISCLOSED: "PASS_DISCLOSED",
    OUTCOME_PASS: "PASS",
}
OUTCOME_LABELS = {
    OUTCOME_FAILURE: "failure",
    OUTCOME_UNSTABLE: "unstable",
    OUTCOME_UNABLE: "unable to check",
    OUTCOME_PASS_DISCLOSED: "pass (sensitivity disclosed)",
    OUTCOME_PASS: "pass",
}
PASSING_OUTCOMES = frozenset({OUTCOME_PASS, OUTCOME_PASS_DISCLOSED})
BLOCKING_OUTCOMES = frozenset({OUTCOME_FAILURE, OUTCOME_UNSTABLE})
"""Outcomes that keep an answer from being accepted while retries remain."""

ANSWER_UNCHECKED = "unchecked"
"""An answer no check ran on (verification disabled, or the step budget ran out)."""

# Which retry budget a revision draws on, and what started it.
BUDGET_TOOL_ERROR = "tool_error"
BUDGET_CHECK = "check"
TRIGGER_TOOL_ERROR = "tool_error"
TRIGGER_CHECK_FAILURE = "check_failure"
TRIGGER_CHECK_UNSTABLE = "check_unstable"


def worst_outcome(outcomes: "list[str] | tuple[str, ...]") -> str:
    """The outcome several checks combine to: failure > unstable > unable to
    check > pass (sensitivity disclosed) > pass."""
    present = set(outcomes)
    return next((o for o in OUTCOMES_WORST_FIRST if o in present), OUTCOME_PASS)


def verified_from_outcome(outcome: str) -> bool | None:
    """The legacy ``verified`` flag of an answer, derived from its outcome:
    pass / pass (sensitivity disclosed) -> True; unstable / failure -> False;
    unchecked / unable to check -> None. Kept for old readers only -- no
    decision in the agent is taken from it."""
    if outcome in PASSING_OUTCOMES:
        return True
    if outcome in BLOCKING_OUTCOMES:
        return False
    return None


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
    """Structured verifier output (CLAUDE.md section 9).

    ``outcome`` is the result of the check; ``passed`` is the older two-valued
    flag and is always derived from it (``True`` only for the two passing
    outcomes), so the two can never disagree."""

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
    outcome: str = ""
    """One of the ``OUTCOME_*`` values. Left empty it is taken from ``passed``
    (``pass`` / ``failure``)."""
    issues: list[dict[str, Any]] = field(default_factory=list)
    """For a combined result: every check that did not plainly pass, worst
    first, as ``{"method", "outcome", "reason"}``."""

    def __post_init__(self) -> None:
        if not self.outcome:
            self.outcome = OUTCOME_PASS if self.passed else OUTCOME_FAILURE
        if self.outcome not in OUTCOME_STATUS:
            raise ValueError(f"unknown check outcome {self.outcome!r}; expected one of {sorted(OUTCOME_STATUS)}")
        self.passed = self.outcome in PASSING_OUTCOMES

    @property
    def status(self) -> str:
        return OUTCOME_STATUS[self.outcome]

    @property
    def blocks_answer(self) -> bool:
        """Failure or unstable: an answer resting on this is sent back while retries remain."""
        return self.outcome in BLOCKING_OUTCOMES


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
    """Legacy flag, always ``verified_from_outcome(outcome)``."""
    verification_reason: str = ""
    accepted: bool = True
    timestamp: str = field(default_factory=_now)
    origin: str = "selector"
    """``"selector"`` if the model proposed it as a decision at ``step``;
    ``"max_steps"`` for the best-effort answer synthesized after the step
    budget ran out (it belongs to no decision, though it shares the last step number)."""
    outcome: str = ""
    """How the answer checks ended: an ``OUTCOME_*`` value, or ``"unchecked"``."""
    provenance: dict[str, Any] = field(default_factory=dict)
    """Where the answer comes from (``agent/provenance.py``), three things
    kept apart: ``declared_source_steps`` (what the model said; ``None`` if
    nothing), ``verified_source_steps`` (declared steps whose output really
    contains what the answer states) and ``inferred_source_steps`` (a guess
    from number matching when nothing was declared). Also ``source_chain``,
    ``status`` (``verified`` / ``verified_incomplete`` / ``undetermined`` /
    ``rejected`` / ``unstable`` / ``not_checked``) and the reasons. Empty for runs saved before this existed."""

    declaration: dict[str, Any] = field(default_factory=dict)
    """What the model declared about how the answer was computed, and what the
    check made of it (``agent/declaration.py``): ``declared``, ``status``
    (``contradicted`` / ``unverifiable`` / ``missing`` / ``consistent`` /
    ``not_checked``), per-field detail and reasons. A field of its own: it is
    not one of the check outcomes, and only ``contradicted`` affects the
    outcome. Empty for runs saved before this existed."""

    def __post_init__(self) -> None:
        if not self.outcome:
            self.outcome = {True: OUTCOME_PASS, False: OUTCOME_FAILURE}.get(self.verified, ANSWER_UNCHECKED)
        self.verified = verified_from_outcome(self.outcome)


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
    trigger: str = ""
    """What started it: ``tool_error``, ``check_failure`` or ``check_unstable``."""
    budget: str = ""
    """The retry budget it draws on: ``tool_error`` or ``check``."""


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
    """The status of the step check (``PASS``, ``PASS_DISCLOSED``,
    ``UNABLE_TO_CHECK``, ``UNSTABLE``, ``FAIL``); ``None`` before the check
    or when verification is disabled."""
    verification_reason: str = ""
    interpretation: str = ""
    """The model's own reading of this result, given with its next decision."""
    timestamp: str = field(default_factory=_now)

    @property
    def failed(self) -> bool:
        """The tool raised or a check failed. An unstable or unchecked result
        is not a failed action."""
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
    """Retries granted so far, over both budgets."""
    tool_error_retries: int = 0
    """Retries granted after a tool raised an error."""
    check_revisions: int = 0
    """Retries granted after a check ended in failure or unstable."""
    final_answer: str | None = None
    llm_usage: dict[str, Any] = field(default_factory=dict)

    working_frame_changes: list[dict[str, Any]] = field(default_factory=list)
    """Every time a tool replaced the shared working dataset (see
    ``set_working_dataframe``): step, tool, row/column counts before and after,
    whether the tool edited the frame in place, and the code that did it."""
    initial_dataframe: pd.DataFrame | None = field(default=None, repr=False)
    """The dataset as the run received it. Never modified; replaying the logged
    tool calls from it reproduces the working dataset. Not part of the log."""
    last_input_dataframe: pd.DataFrame | None = field(default=None, repr=False)
    """The working dataset the most recent tool ran on, before it ran. Set by
    the executor, read by verification (e.g. the duplicate-sensitivity check).
    Not part of the log."""
    step_inputs: dict[int, pd.DataFrame] = field(default_factory=dict, repr=False)
    """The working dataset each step ran on, before it ran (step -> frame).
    Set by the executor; read by the ``verification`` tool to replay a step
    on an alternative treatment of exactly the data it saw. Not part of the log."""
    reliability: dict[str, Any] | None = None
    """The accepted answer's reliability flag (``agent/coverage.py``):
    which data-quality findings its computation used and whether a
    verification step examined them. Recorded for every system."""
    candidate_review: dict[str, Any] | None = None
    """The independent reviewer's decision (``agent/reviewer.py``), with the
    analyst's choice at that moment. ``None`` when no review ran."""
    data_handling_instruction: bool = True
    """Round-5 ablation: whether the findings header asks to decide handling from the task."""
    answer_checks_blocking: bool = True
    """Whether a failed answer check could hold the answer back in this run
    (``AgentConfig.answer_checks_blocking``). Recorded so a reader can tell a
    rejecting check from a recorded-only one; the agent never reads it."""
    review_note: str = ""
    """The facts the pre-answer review showed (empty when there was none)."""
    answer_reviewed: bool = False
    """Whether the one pre-answer review (``AgentConfig.answer_review_enabled``)
    has already held an answer back."""

    def __post_init__(self) -> None:
        if self.initial_dataframe is None:
            self.initial_dataframe = self.dataframe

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

    def set_working_dataframe(
        self,
        dataframe: pd.DataFrame,
        tool_name: str,
        code: str | None = None,
        rows_before: int | None = None,
        columns_before: list[str] | None = None,
        in_place: bool = False,
    ) -> None:
        """Make ``dataframe`` the shared working dataset that every later tool
        reads. Called when a tool reassigns or edits ``df`` (e.g. a cleaning
        snippet), so cleaning done in one step is visible to all later steps.

        ``rows_before`` / ``columns_before`` are the shape *before* the tool ran
        (default: the current working dataset). ``in_place`` records that the
        tool edited the frame it was handed rather than assigning a new one."""
        if rows_before is None:
            rows_before = len(self.dataframe)
        if columns_before is None:
            columns_before = [str(c) for c in self.dataframe.columns]
        self.working_frame_changes.append(
            {
                "step": self.step_count,
                "tool": tool_name,
                "rows_before": rows_before,
                "rows_after": len(dataframe),
                "columns_before": list(columns_before),
                "columns_after": [str(c) for c in dataframe.columns],
                "in_place": in_place,
                "code": code,
                "rolled_back": False,
                "rollback_reason": "",
            }
        )
        self.dataframe = dataframe

    def rollback_working_dataframe(self, reason: str) -> dict[str, Any] | None:
        """Undo the change the current step made to the working dataset, if it
        made one: every later step reads the dataset as it was before this
        step. Called when the step's check ends in failure. Returns the change
        record that was undone, or ``None`` if the step changed nothing."""
        change = next(
            (c for c in reversed(self.working_frame_changes) if c["step"] == self.step_count and not c.get("rolled_back")),
            None,
        )
        if change is None or self.last_input_dataframe is None:
            return None
        self.dataframe = self.last_input_dataframe
        change["rolled_back"] = True
        change["rollback_reason"] = reason
        return change

    def effective_frame_changes(self) -> list[dict[str, Any]]:
        """The changes that are part of the working dataset now (not undone)."""
        return [c for c in self.working_frame_changes if not c.get("rolled_back")]

    def exhausted_budgets(self) -> list[str]:
        """Retry budgets (``tool_error``, ``check``) that have already refused a retry."""
        return sorted({r.budget for r in self.revisions if not r.should_retry and r.budget})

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

    def rejected_answers(self) -> list["AnswerAttempt"]:
        """Answers a check actually rejected: submitted by the agent, not accepted,
        with a failing or unstable outcome. An answer held by the pre-answer review
        or the reviewer (origin ``review`` / ``candidate_review``) is not a
        rejection: in round 4 its answer-check outcome is only recorded. Showing it
        as "rejected (failed verification)" misled the agent in 7 of 37 held runs
        of the round-4 formal experiment (docs/evaluation/ROUND4_RESULTS.md)."""
        return [
            a for a in self.answer_attempts
            if not a.accepted and a.outcome in BLOCKING_OUTCOMES and a.origin not in ("review", "candidate_review")
        ]

    def verification_status(self) -> dict[str, Any]:
        """Where verification stands: how the latest step check went, which
        failed step checks have not been followed by a passing one, and how
        many candidate final answers were rejected."""
        step_checks = [v for v in self.verifications if v.scope == "step"]
        open_failures = []
        for index, check in enumerate(step_checks):
            if check.blocks_answer and not any(later.passed for later in step_checks[index + 1 :]):
                open_failures.append(
                    {"step": check.step, "method": check.method, "reason": check.reason, "outcome": check.outcome}
                )
        return {
            "last_step_check": (step_checks[-1].status if step_checks else "none"),
            "n_step_checks": len(step_checks),
            "open_failures": open_failures,
            "unable_to_check": sum(1 for v in step_checks if v.outcome == OUTCOME_UNABLE),
            "rejected_final_answers": sum(1 for a in self.rejected_answers()),
        }

    def record_verification(
        self,
        passed: bool,
        reason: str,
        method: str,
        evidence: dict[str, Any] | None = None,
        confidence: float | None = None,
        scope: str = "step",
        outcome: str = "",
        issues: list[dict[str, Any]] | None = None,
    ) -> VerificationResult:
        record = VerificationResult(
            passed=passed,
            reason=reason,
            method=method,
            evidence=evidence or {},
            confidence=confidence,
            step=self.step_count,
            scope=scope,
            outcome=outcome,
            issues=list(issues or []),
        )
        self.verifications.append(record)
        if record.blocks_answer:  # an unchecked result is not a failure and is not listed as one
            label = "final-answer verification" if scope == "final" else "verification"
            if record.outcome == OUTCOME_UNSTABLE:
                label += " (unstable, not a failure)"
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
        outcome: str = "",
        provenance: dict[str, Any] | None = None,
        declaration: dict[str, Any] | None = None,
    ) -> AnswerAttempt:
        """``outcome`` decides ``verified``; ``verified`` is only read when no
        outcome is given (older callers)."""
        attempt = AnswerAttempt(
            step=self.step_count,
            answer=answer,
            verified=verified,
            verification_reason=verification_reason,
            accepted=accepted,
            origin=origin,
            outcome=outcome,
            provenance=dict(provenance or {}),
            declaration=dict(declaration or {}),
        )
        self.answer_attempts.append(attempt)
        return attempt

    def record_revision(
        self,
        trigger_reason: str,
        action: str,
        should_retry: bool,
        details: str = "",
        trigger: str = "",
        budget: str = BUDGET_CHECK,
    ) -> RevisionRecord:
        """Record a revision decision. A granted retry (``should_retry``) uses
        one unit of its budget; a refused one (budget used up) is recorded but
        counts nothing."""
        if should_retry:
            self.revision_count += 1
            if budget == BUDGET_TOOL_ERROR:
                self.tool_error_retries += 1
            else:
                self.check_revisions += 1
        record = RevisionRecord(
            step=self.step_count,
            trigger_reason=trigger_reason,
            action=action,
            should_retry=should_retry,
            details=details,
            trigger=trigger,
            budget=budget,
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
            "tool_error_retries": self.tool_error_retries,
            "check_revisions": self.check_revisions,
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
            "tool_error_retries": self.tool_error_retries,
            "check_revisions": self.check_revisions,
            "final_answer": self.final_answer,
            "working_frame_changes": [dict(c) for c in self.working_frame_changes],
            "reliability": self.reliability,
            "answer_reviewed": self.answer_reviewed,
            "review_note": self.review_note,
            "answer_checks_blocking": self.answer_checks_blocking,
            "data_handling_instruction": self.data_handling_instruction,
            "candidate_review": self.candidate_review,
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
