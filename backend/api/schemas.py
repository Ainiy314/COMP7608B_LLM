"""Pydantic request/response schemas for the FastAPI backend.

These are pure data shapes -- no business logic lives here (see
``backend/api/service.py``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetSource(BaseModel):
    """Where the dataset for this analysis comes from.

    ``csv_text`` lets the frontend read a user-picked file client-side
    (FileReader) and send its content as plain text, so the backend never
    needs multipart file-upload handling for this first HTTP-only phase.
    """

    kind: Literal["sample", "csv_text"] = "sample"
    csv_text: str | None = None


class AgentConfigOverrides(BaseModel):
    """Optional per-request overrides, primarily for ablation testing
    (CLAUDE.md section 15) from the UI/API rather than only from code."""

    max_steps: int | None = None
    max_revisions: int | None = None
    tool_selection_mode: Literal["dynamic", "fixed"] | None = None
    fixed_tool_sequence: list[str] | None = None
    verification_enabled: bool | None = None
    revision_enabled: bool | None = None


class AnalyzeRequest(BaseModel):
    task: str
    dataset: DatasetSource = Field(default_factory=DatasetSource)
    system: str | None = None
    """Which system to run: one of ``GET /api/systems`` (default ``full_system``)."""
    config: AgentConfigOverrides | None = None


class ToolSelectionOut(BaseModel):
    step: int
    selected_tool: str
    reason: str
    candidate_tools: list[str]
    arguments: dict[str, Any]
    relevance: float | None = None
    expected_reliability: float | None = None
    estimated_cost: float | None = None
    confidence: float | None = None
    timestamp: str


class ObservationOut(BaseModel):
    step: int
    tool_name: str
    tool_input: dict[str, Any]
    status: str
    summary: str
    data: dict[str, Any]
    artifacts: list[str]
    error: str | None = None
    latency_ms: float | None = None
    timestamp: str


class VerificationOut(BaseModel):
    step: int
    passed: bool
    status: str
    outcome: str | None = None
    """failure / unstable / unable_to_check / pass_disclosed / pass. ``passed`` is derived from it."""
    issues: list[dict[str, Any]] = Field(default_factory=list)
    reason: str
    method: str
    evidence: dict[str, Any]
    confidence: float | None = None
    timestamp: str


class RevisionOut(BaseModel):
    step: int
    trigger_reason: str
    action: str
    should_retry: bool
    details: str
    timestamp: str
    trigger: str = ""
    budget: str = ""


class EventOut(BaseModel):
    event_type: str
    step: int
    tool: str | None = None
    action: str | None = None
    reason: str | None = None
    observation: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    metadata: dict[str, Any]
    timestamp: str


class CandidateOut(BaseModel):
    """The model's evaluation of one candidate tool at a decision, next to the
    tool's static priors (which are shown to the model but decide nothing)."""

    tool: str
    relevance: float | None = None
    expected_reliability: float | None = None
    estimated_cost: float | None = None
    rationale: str = ""
    prior_expected_reliability: float | None = None
    prior_estimated_cost: float | None = None
    capabilities: list[str] = Field(default_factory=list)


class SelectionOut(BaseModel):
    selected_tool: str | None = None
    reason: str = ""
    confidence: float | None = None
    relevance: float | None = None
    expected_reliability: float | None = None
    estimated_cost: float | None = None
    next_objective: str = ""
    candidate_tools: list[str] = Field(default_factory=list)
    candidates: list[CandidateOut] = Field(default_factory=list)
    initiated_by: str = "agent"
    """``agent`` (the model chose this step) or ``system`` (round 4: run at the
    pre-answer review)."""


class StepObservationOut(BaseModel):
    status: str
    summary: str = ""
    view: str = ""
    """The compact result text the model read (not the raw tool output)."""
    error: str | None = None
    interpretation: str = ""
    """The model's own reading of this result, given with its next decision."""
    artifacts: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    timestamp: str | None = None


class FindingOut(BaseModel):
    step: int
    kind: str
    description: str
    column: str | None = None
    count: int | None = None
    source: str = "inspection"


class StateUpdateOut(BaseModel):
    new_findings: list[FindingOut] = Field(default_factory=list)
    action_recorded: dict[str, Any] | None = None
    intermediate_result_key: str | None = None
    working_dataset_rolled_back: bool = False
    subtask: str = ""


class StepVerificationOut(BaseModel):
    status: str
    outcome: str | None = None
    issues: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool
    method: str
    reason: str
    confidence: float | None = None
    scope: str = "step"
    evidence: dict[str, Any] = Field(default_factory=dict)
    blocking: bool | None = None
    """Final-answer checks only: whether a failure could hold the answer back. ``False`` in
    round 4, where answer checks are recorded but never reject. ``None`` = not known."""


class StepRevisionOut(BaseModel):
    step: int
    trigger_reason: str
    action: str
    should_retry: bool
    details: str = ""
    trigger: str = ""
    budget: str = ""


class StepAnswerOut(BaseModel):
    text: str
    outcome: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    """declared_source_steps (the model's statement), verified_source_steps, inferred_source_steps,
    source_chain, status, reasons. Empty for runs saved before provenance existed."""
    declaration: dict[str, Any] = Field(default_factory=dict)
    """What the model declared about how the answer was computed and what the check made of it:
    declared, status (contradicted / unverifiable / missing / consistent / not_checked), fields,
    reasons. Separate from the check outcome. Empty for runs saved before declarations existed."""
    verified: bool | None = None
    accepted: bool = True
    verification_reason: str = ""
    origin: str = "selector"
    note: str = ""


class UnderstandingOut(BaseModel):
    task: str
    objective: str
    expected_output: str = ""
    candidate_operations: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    llm_used: bool = False
    fallback: bool = False
    fallback_reason: str = ""


class StepEventOut(BaseModel):
    """One internal event, in the step-level vocabulary
    (task_understanding, tool_selection, tool_execution, observation,
    state_update, verification, revision, final_answer)."""

    kind: str
    source_event: str
    label: str
    timestamp: str


class TrajectoryStepOut(BaseModel):
    """One user-understandable agent step (see ``agent/trajectory.py``)."""

    step_id: str
    step_index: int
    step_type: Literal["task_understanding", "tool_action", "final_answer"]
    title: str
    status: Literal[
        "completed", "failed", "verification_failed", "unstable", "not_checked", "rejected", "accepted_with_warning"
    ]
    tool_name: str | None = None
    objective: str = ""
    subtask: str = ""
    selection: SelectionOut | None = None
    arguments: dict[str, Any] | None = None
    observation: StepObservationOut | None = None
    state_update: StateUpdateOut | None = None
    verification: StepVerificationOut | None = None
    revision: StepRevisionOut | None = None
    answer: StepAnswerOut | None = None
    understanding: UnderstandingOut | None = None
    error: str | None = None
    timestamp: str | None = None
    latency_ms: float | None = None
    events: list[StepEventOut] = Field(default_factory=list)


class FinalAnswerOut(BaseModel):
    text: str | None = None
    outcome: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    declaration: dict[str, Any] = Field(default_factory=dict)
    verified: bool | None = None
    verification_reason: str = ""
    origin: str | None = None
    reliability: dict[str, Any] | None = None
    """Round 4: the answer's reliability flag (``agent/coverage.py``):
    flag, for_review, and the facts it rests on."""
    review_note: str = ""
    candidate_review: dict[str, Any] | None = None
    n_attempts: int = 0
    n_rejected: int = 0


class AnalysisStateOut(BaseModel):
    """The agent's working memory at the end of the run -- what its decisions
    were made from. Distinct from the step trajectory, which records what it did."""

    original_task: str
    current_objective: str = ""
    expected_output: str = ""
    current_subtask: str = ""
    subtask_history: list[dict[str, Any]] = Field(default_factory=list)
    candidate_operations: list[str] = Field(default_factory=list)
    dataset: dict[str, Any] = Field(default_factory=dict)
    data_quality_findings: list[FindingOut] = Field(default_factory=list)
    completed_actions: list[dict[str, Any]] = Field(default_factory=list)
    failed_actions: list[dict[str, Any]] = Field(default_factory=list)
    verification_status: dict[str, Any] = Field(default_factory=dict)
    revision_history: list[StepRevisionOut] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    intermediate_result_keys: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class AnalyzeResponse(BaseModel):
    task: str
    dataset_info: dict[str, Any]
    final_answer: str | None
    tool_selections: list[ToolSelectionOut]
    observations: list[ObservationOut]
    verifications: list[VerificationOut]
    revisions: list[RevisionOut]
    events: list[EventOut]
    artifacts: list[str]
    """Web-accessible URLs (under /artifacts/...), not local filesystem paths."""
    failures: list[str]
    unresolved_questions: list[str]
    step_count: int
    revision_count: int
    answer: FinalAnswerOut = Field(default_factory=FinalAnswerOut)
    trajectory: list[TrajectoryStepOut] = Field(default_factory=list)
    """The run as user-understandable steps, in order (step 0 = task understanding)."""
    analysis_state: AnalysisStateOut | None = None
    """The agent's working memory at the end of the run."""
    cost: dict[str, Any] = Field(default_factory=dict)
    system: str = ""
    """The system that ran (its name in ``configs/experiment.json``)."""
    system_label: str = ""
    run_id: str = ""
    """The id this run was saved under (``GET /api/runs/{run_id}`` returns it again)."""
    working_frame_changes: list[dict[str, Any]] = Field(default_factory=list)
    """Each time a tool replaced the dataset every later tool reads (step, tool, rows before/after, code)."""


class SystemOut(BaseModel):
    name: str
    label: str
    description: str
    kind: str


class SystemsResponse(BaseModel):
    systems: list[SystemOut]
    default: str


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
