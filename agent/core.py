"""Agent orchestrator: the workflow loop from CLAUDE.md section 3.

    Task -> Task Understanding -> Dynamic Tool Selection -> Tool Execution
    -> Observation -> Verification -> PASS -> Final Answer

    Verification -> FAIL -> Adaptive Revision -> Dynamic Tool Selection -> ...

This module only orchestrates: it calls ``ToolSelector`` to decide what
happens next, ``ToolExecutor`` to run a tool, ``Verifier`` to check the
result, and ``Reviser`` to decide whether to keep trying after a FAIL. It
does not itself implement tool-selection, execution, or verification
logic -- see ``agent/selector.py``, ``agent/executor.py``,
``agent/verifier.py``, ``agent/revision.py``.

Two config flags support the ablations required by CLAUDE.md section 15
(fixed vs dynamic tool selection; verification vs none) and the baselines
in section 13:

* ``tool_selection_mode="fixed"`` makes the agent use
  ``FixedSequenceSelector`` instead of the LLM-driven ``ToolSelector``
  (Baseline 2).
* ``verification_enabled=False`` skips the verify/revise loop entirely
  (Baseline 3), while ``revision_enabled=False`` keeps verification but
  disables the adaptive-revision response to a FAIL, so the two
  mechanisms can be toggled independently.

Verification applies to every tool observation *and* to each candidate
final answer: an answer that fails verification is not returned while
revision budget remains -- control goes back to tool selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from agent.coverage import reliability_flag, review_facts, review_text
from agent.reviewer import CandidateReviewer, ConsistentCandidateReviewer, analyst_choice
from tools.verification import VerificationTool
from agent.declaration import unchecked_declaration
from agent.events import EventType
from agent.executor import ToolExecutor
from agent.llm import LLMInterface
from agent.revision import Reviser
from agent.selector import FixedSequenceSelector, SelectorProtocol, ToolSelector
from agent.state import ANSWER_UNCHECKED, OUTCOME_FAILURE, OUTCOME_UNSTABLE, AnalysisState
from agent.state_update import update_after_observation, update_after_verification
from agent.understanding import TaskUnderstander
from agent.verifier import Verifier
from tools.registry import ToolRegistry

ToolSelectionMode = Literal["dynamic", "fixed"]

_MAX_STEPS_DEFAULT = 8
_MAX_REVISIONS_DEFAULT = 2
_MAX_TOOL_ERROR_RETRIES_DEFAULT = 2


@dataclass
class AgentConfig:
    max_steps: int = _MAX_STEPS_DEFAULT
    max_revisions: int = _MAX_REVISIONS_DEFAULT
    """Revisions allowed after a check ended in failure or unstable."""
    max_tool_error_retries: int = _MAX_TOOL_ERROR_RETRIES_DEFAULT
    """Retries allowed after a tool raised an error (a separate budget)."""
    tool_selection_mode: ToolSelectionMode = "dynamic"
    fixed_tool_sequence: list[str] = field(default_factory=list)
    fixed_fill_arguments_with_llm: bool = True
    """DECISION[D1]: in fixed mode, whether the LLM fills in the arguments of
    each (fixed) tool. ``False`` = tools run with no arguments, so any tool
    that requires arguments fails."""
    verification_enabled: bool = True
    revision_enabled: bool = True
    task_understanding_enabled: bool = True
    disabled_verification_checks: list[str] = field(default_factory=list)
    """Names of verification checks to switch off (DECISION[D4])."""
    verification_tool_enabled: bool = False
    """Round 4: the agent has the ``verification`` tool (``tools/verification.py``)
    and decides itself whether and how to verify. Off: the tool does not exist
    for this system (B3 has no verification of any kind)."""
    answer_review_enabled: bool = False
    """Round 4: the first final answer is held back once when the code finds
    that its computation used flagged columns no verification examined, or
    rests on a step whose result depends on a data-handling choice. The agent
    sees the facts and decides; the next answer is not held again."""
    review_auto_sensitivity: bool = False
    """Round 4, C: when the pre-answer review finds a flagged column the answer
    used and no verification examined, the system runs the ``verification``
    sensitivity for it (at most two, as visible steps marked
    ``initiated_by='review'``). No change: the concern is settled and the
    answer is not held for it. A change: both candidates are shown (and judged
    by the independent reviewer when that is on); the analyst decides."""
    candidate_review_enabled: bool = False
    candidate_reviewer_provider: str | None = None
    candidate_review_consistency_check: bool = False
    candidate_review_contract_required: bool = False
    """Round 4, B: when a sensitivity run showed that the answer depends on a
    data-handling choice, an independent reviewer (``agent/reviewer.py``, a
    separate LLM call with a restricted context) chooses between the two
    candidate results. Not binding: if it differs from the analyst's choice,
    the answer is held once and the analyst decides."""
    data_handling_instruction: bool = True
    """Round-5 ablation only (docs/evaluation/ROUND5_PREREG.md). True (every system so far):
    the selection prompt says to handle a data-quality finding "the way the task specifies"
    and the state asks to decide that from the task. False: both are removed, nothing replaces them."""
    answer_checks_blocking: bool = True
    """Whether a failed or unstable *answer* check holds the answer back
    (rounds 1-3). Round 4 sets it to False: answer checks are recorded and feed
    the reliability flag, but do not reject; step guardrails still apply."""
    finding_coverage_enabled: bool = False
    """A7 finding coverage (``agent/coverage.py``). Added after freeze-v2 and
    off by default, so the formal-v2 systems are unchanged."""


class Agent:
    """Coordinates task understanding, tool selection, execution,
    observation, verification, and adaptive revision."""

    def __init__(
        self,
        llm: LLMInterface,
        tools: ToolRegistry | None = None,
        selector: SelectorProtocol | None = None,
        executor: ToolExecutor | None = None,
        verifier: Verifier | None = None,
        reviser: Reviser | None = None,
        understander: TaskUnderstander | None = None,
        config: AgentConfig | None = None,
        reviewer_llm: LLMInterface | None = None,
    ) -> None:
        self.llm = llm
        self.reviewer_llm = reviewer_llm if reviewer_llm is not None else llm
        self.tools = tools or ToolRegistry()
        self.config = config or AgentConfig()
        self.selector = selector or self._default_selector()
        self.executor = executor or ToolExecutor(self.tools)
        self.verifier = verifier or Verifier(
            disabled=set(self.config.disabled_verification_checks),
            finding_coverage=self.config.finding_coverage_enabled,
        )
        self.reviser = reviser or Reviser(
            max_revisions=self.config.max_revisions, max_tool_error_retries=self.config.max_tool_error_retries
        )
        self.understander = understander or TaskUnderstander(self.llm)
        if self.config.verification_tool_enabled and "verification" not in self.tools:
            # A copy: a registry shared with other systems must not gain the tool.
            self.tools = ToolRegistry([self.tools.get(n) for n in self.tools.names()] + [VerificationTool(require_contract=self.config.candidate_review_contract_required)])
            self.executor = executor or ToolExecutor(self.tools)
            if selector is None:
                self.selector = self._default_selector()

    def _default_selector(self) -> SelectorProtocol:
        if self.config.tool_selection_mode == "fixed":
            if not self.config.fixed_tool_sequence:
                raise ValueError(
                    "tool_selection_mode='fixed' needs a non-empty fixed_tool_sequence "
                    "(an experimental-design decision, see DECISIONS.md D1)"
                )
            fill_llm = self.llm if self.config.fixed_fill_arguments_with_llm else None
            return FixedSequenceSelector(list(self.config.fixed_tool_sequence), llm=fill_llm, registry=self.tools)
        return ToolSelector(self.llm, self.tools, data_handling_instruction=self.config.data_handling_instruction)

    def run(self, task: str, dataframe: pd.DataFrame, dataset_info: dict | None = None) -> AnalysisState:
        usage_before = self.llm.usage.snapshot()
        reviewer_before = self.reviewer_llm.usage.snapshot()
        state = self._run(task, dataframe, dataset_info)
        state.llm_usage = self.llm.usage.delta(usage_before).to_dict()
        if self.reviewer_llm is not self.llm:
            extra = self.reviewer_llm.usage.delta(reviewer_before).to_dict()
            for key, value in extra.items():
                state.llm_usage[key] += value
        return state

    def _run(self, task: str, dataframe: pd.DataFrame, dataset_info: dict | None) -> AnalysisState:
        state = AnalysisState(
            task=task,
            dataframe=dataframe,
            initial_dataframe=dataframe.copy(),
            dataset_info=dataset_info or _default_dataset_info(dataframe),
        )
        state.answer_checks_blocking = self.config.answer_checks_blocking
        state.data_handling_instruction = self.config.data_handling_instruction
        state.add_event(EventType.TASK_STARTED, reason=task)
        self._understand_task(state)

        while state.step_count < self.config.max_steps:
            state.next_step()
            decision = self.selector.select(state)
            self._absorb_decision(state, decision)

            state.add_event(
                EventType.TOOL_SELECTED,
                tool=decision.selected_tool,
                action=decision.action,
                reason=decision.reason,
                metadata={
                    "relevance": decision.relevance,
                    "expected_reliability": decision.expected_reliability,
                    "estimated_cost": decision.estimated_cost,
                    "confidence": decision.confidence,
                    "next_objective": decision.next_objective,
                    "interpretation": decision.interpretation,
                    "candidates": decision.candidates,
                },
            )

            if decision.action == "final_answer":
                if self._handle_final_answer(state, decision):
                    return state
                continue  # answer rejected by verification -> back to tool selection

            state.record_tool_selection(
                selected_tool=decision.selected_tool or "",
                reason=decision.reason,
                candidate_tools=self.tools.names(),
                arguments=decision.arguments,
                relevance=decision.relevance,
                expected_reliability=decision.expected_reliability,
                estimated_cost=decision.estimated_cost,
                confidence=decision.confidence,
                candidates=decision.candidates,
                next_objective=decision.next_objective,
            )
            self._execute_and_verify(state, decision.selected_tool or "", decision.arguments)

        state.unresolved_questions.append("reached max_steps without a final answer")
        self._accept_answer(
            state,
            self._best_effort_answer(state),
            outcome=ANSWER_UNCHECKED,
            origin="max_steps",
            provenance=_unchecked_provenance(None),
            declaration=unchecked_declaration(None),
        )
        return state

    # ---- internal steps -------------------------------------------------

    def _absorb_decision(self, state: AnalysisState, decision) -> None:
        """Fold what the model said alongside its choice into the state: its
        reading of the latest result, any data-quality facts it reports, and
        the objective of the action it is about to take."""
        state.annotate_last_action(decision.interpretation)
        for text in decision.findings:
            state.add_finding("reported_by_model", text, source="llm")
        if decision.action == "call_tool":
            state.set_subtask(decision.next_objective)

    def _understand_task(self, state: AnalysisState) -> None:
        if not self.config.task_understanding_enabled:
            state.current_objective = state.task
            state.add_event(EventType.TASK_UNDERSTOOD, reason=state.task, metadata={"llm_used": False})
            return

        understanding = self.understander.understand(state.task, state.dataset_info)
        state.current_objective = understanding.objective
        state.expected_output = understanding.expected_output
        state.candidate_operations = understanding.candidate_operations
        state.unresolved_questions.extend(understanding.ambiguities)
        state.add_event(
            EventType.TASK_UNDERSTOOD,
            reason=understanding.objective,
            metadata={
                "llm_used": True,
                "expected_output": understanding.expected_output,
                "candidate_operations": understanding.candidate_operations,
                "ambiguities": understanding.ambiguities,
                "fallback": understanding.fallback,
                "fallback_reason": understanding.fallback_reason,
            },
        )

    def _handle_final_answer(self, state: AnalysisState, decision) -> bool:
        """Verify a candidate final answer. Returns True if the run should
        end (answer accepted), False if it was rejected and the loop should
        return to tool selection."""
        answer = decision.final_answer or self._best_effort_answer(state)
        state.record_tool_selection(
            selected_tool="(none)",
            reason=decision.reason,
            candidate_tools=self.tools.names(),
        )
        # What the model says the answer rests on. A statement: the provenance
        # check decides what is actually supported.
        declared = decision.source_steps
        # How the model says the answer was computed: also a statement. With
        # verification off it is kept and not checked.
        analysis = getattr(decision, "analysis", None)
        data_handling = getattr(decision, "data_handling", None)
        if not self.config.verification_enabled:
            return self._accept_answer(
                state,
                answer,
                outcome=ANSWER_UNCHECKED,
                provenance=_unchecked_provenance(declared),
                declaration=unchecked_declaration(analysis),
            )

        verification = self._check_answer(state, answer, declared, analysis, data_handling)
        provenance = verification.evidence.get("provenance") or _unchecked_provenance(declared)
        declaration = verification.evidence.get("declaration") or unchecked_declaration(analysis)
        if self._hold_for_review(state, answer, verification, provenance, declaration, declared):
            return False
        if self._hold_for_candidate_review(state, answer, verification, provenance, declaration, declared):
            return False
        # Only failure and unstable keep an answer back (and only while answer checks block).
        if not verification.blocks_answer or not self.config.answer_checks_blocking:
            return self._accept_answer(
                state,
                answer,
                outcome=verification.outcome,
                reason=verification.reason,
                provenance=provenance,
                declaration=declaration,
            )

        if not self.config.revision_enabled:
            what = "failed verification" if verification.outcome == OUTCOME_FAILURE else "is unstable"
            state.unresolved_questions.append(
                f"step {state.step_count}: final answer {what}, revision disabled ({verification.reason})"
            )
            return self._accept_answer(
                state,
                answer,
                outcome=verification.outcome,
                reason=verification.reason,
                provenance=provenance,
                declaration=declaration,
            )

        if self._revise(state, verification).should_retry:
            state.record_answer_attempt(
                answer,
                verified=None,
                verification_reason=verification.reason,
                accepted=False,
                outcome=verification.outcome,
                provenance=provenance,
                declaration=declaration,
            )
            return False
        return self._accept_answer(
            state,
            answer,
            outcome=verification.outcome,
            reason=verification.reason,
            provenance=provenance,
            declaration=declaration,
        )

    def _hold_for_review(self, state, answer, verification, provenance, declaration, declared) -> bool:
        """The one pre-answer review (round 4). Holds the first answer back when
        the code establishes that it used flagged columns no verification step
        examined, or that a step it rests on changes under another data
        treatment, or that a recomputation disagreed. It only shows facts; it
        does not say which answer is right, and it never holds twice."""
        if not self.config.answer_review_enabled or state.answer_reviewed:
            return False
        answer_step = state.step_count  # C below adds steps; the held answer belongs to this one
        sources = list((provenance or {}).get("verified_source_steps") or declared or [])
        facts = review_facts(state, sources)
        auto = self.config.review_auto_sensitivity
        if auto and facts["unverified"]:
            self._review_sensitivity(state, facts)
            facts = review_facts(state, sources)
        # Without C, a dependence the agent itself showed is the reviewer's case (when it is on), not a reason to hold.
        sensitive = facts["sensitive"] if (auto or not self.config.candidate_review_enabled) else []
        if not (facts["unverified"] or sensitive or facts["disagreements"]):
            return False
        if auto and self.config.candidate_review_enabled and facts["sensitive"] and state.candidate_review is None:
            self._run_candidate_review(state, answer, sources, facts)
        state.answer_reviewed = True
        state.review_note = review_text(facts)
        held = state.record_answer_attempt(
            answer,
            verified=None,
            verification_reason="held once for review: " + state.review_note.replace("\n", " "),
            accepted=False,
            origin="review",
            outcome=verification.outcome,
            provenance=provenance,
            declaration=declaration,
        )
        held.step = answer_step
        state.add_event(EventType.STATE_UPDATED, action="final_answer", metadata={"review": facts})
        return True

    _REVIEW_TREATMENT = {
        "outliers": "exclude_outliers",
        "non_numeric_text": "drop_non_numeric",
        "missing_values": "drop_missing",
        "negative_values": "keep_range",
    }
    _REVIEW_ORDER = ("outliers", "non_numeric_text", "negative_values", "missing_values")
    _REVIEW_MAX_CHECKS = 2

    def _review_sensitivity(self, state: AnalysisState, facts: dict) -> None:
        """C: the system runs the sensitivity the review needs, as visible
        ``verification`` steps marked ``initiated_by='review'``. One per flagged
        (column, kind), most consequential kinds first, on the latest replayable
        step that used the column; never past ``max_steps``."""
        replayable = {o.step for o in state.observations if o.tool_name in ("python_analysis", "sql_analysis", "statistical_analysis")}
        items = sorted(facts["unverified"], key=lambda i: self._REVIEW_ORDER.index(i["kind"]) if i["kind"] in self._REVIEW_ORDER else 9)
        done = 0
        for item in items:
            if done >= self._REVIEW_MAX_CHECKS or state.step_count + 1 >= self.config.max_steps:
                break
            steps = [s for s in item["used_in_steps"] if s in replayable]
            if not steps:
                continue
            arguments = {
                "mode": "sensitivity",
                "step": max(steps),
                "treatment": self._REVIEW_TREATMENT[item["kind"]],
                "column": item["column"],
                "initiated_by": "review",
            }
            if item["kind"] == "negative_values":
                arguments.update(low=0, high=1e300)  # finite: the run record must stay strict JSON
            state.next_step()
            state.add_event(EventType.TOOL_STARTED, tool="verification", metadata={"initiated_by": "review"})
            observation = self.executor.execute(state, "verification", arguments)
            state.add_event(
                EventType.TOOL_COMPLETED,
                tool="verification",
                observation={"status": observation.status.value, "summary": observation.summary},
                metadata={"initiated_by": "review"},
            )
            done += 1

    def _run_candidate_review(self, state: AnalysisState, answer: str, sources: list[int], facts: dict) -> dict:
        step = facts["sensitive"][0]["verification_step"]
        observation = next(o for o in state.observations if o.step == step)
        before = self.reviewer_llm.usage.snapshot()
        reviewer_type = ConsistentCandidateReviewer if self.config.candidate_review_consistency_check else CandidateReviewer
        review = reviewer_type(self.reviewer_llm).review(state, observation)
        review["model"] = getattr(self.reviewer_llm, "model", type(self.reviewer_llm).__name__)
        review["independent_client"] = self.reviewer_llm is not self.llm
        review["usage"] = self.reviewer_llm.usage.delta(before).to_dict()
        review["analyst_choice"] = analyst_choice(answer, sources, observation)
        review["agrees"] = review.get("choice") is not None and review.get("choice") == review["analyst_choice"]
        state.candidate_review = review
        state.add_event(EventType.STATE_UPDATED, action="final_answer", metadata={"candidate_review": review})
        return review

    def _hold_for_candidate_review(self, state, answer, verification, provenance, declaration, declared) -> bool:
        """Round 4, B. One independent review per run, on the first sensitivity
        result in the answer's chain that changed. Holds the answer once when
        the reviewer's choice differs from the analyst's."""
        if not self.config.candidate_review_enabled or state.candidate_review is not None:
            return False
        sources = list((provenance or {}).get("verified_source_steps") or declared or [])
        facts = review_facts(state, sources)
        if not facts["sensitive"]:
            return False
        review = self._run_candidate_review(state, answer, sources, facts)
        if review.get("status") != "ok" or review["agrees"]:
            return False
        state.record_answer_attempt(
            answer,
            verified=None,
            verification_reason=f"held once: the independent reviewer chose the {review['choice']} result ({review['reason']})",
            accepted=False,
            origin="candidate_review",
            outcome=verification.outcome,
            provenance=provenance,
            declaration=declaration,
        )
        return True

    def _check_answer(
        self,
        state: AnalysisState,
        answer: str,
        declared_sources: list[int] | None = None,
        analysis: dict | None = None,
        data_handling: list | None = None,
    ):
        """Run the answer checks and record their combined result."""
        state.add_event(
            EventType.VERIFICATION_STARTED, action="final_answer", metadata={"declared_source_steps": declared_sources}
        )
        verification = self.verifier.verify_final(state, answer, declared_sources, analysis, data_handling)
        state.record_verification(
            passed=verification.passed,
            reason=verification.reason,
            method=verification.method,
            evidence=verification.evidence,
            confidence=verification.confidence,
            scope="final",
            outcome=verification.outcome,
            issues=verification.issues,
        )
        state.add_event(
            EventType.VERIFICATION_COMPLETED,
            action="final_answer",
            verification={
                "status": verification.status,
                "outcome": verification.outcome,
                "reason": verification.reason,
                "method": verification.method,
            },
            metadata={
                "provenance": _provenance_summary(verification.evidence.get("provenance")),
                "declaration_status": (verification.evidence.get("declaration") or {}).get("status"),
            },
        )
        return verification

    def _accept_answer(
        self,
        state: AnalysisState,
        answer: str,
        outcome: str,
        reason: str = "",
        origin: str = "selector",
        provenance: dict | None = None,
        declaration: dict | None = None,
    ) -> bool:
        state.record_answer_attempt(
            answer,
            verified=None,
            verification_reason=reason,
            accepted=True,
            origin=origin,
            outcome=outcome,
            provenance=provenance,
            declaration=declaration,
        )
        state.final_answer = answer
        record = provenance or {}
        sources = list(record.get("verified_source_steps") or record.get("declared_source_steps") or [])
        state.reliability = reliability_flag(state, sources)
        review = state.candidate_review
        if review and review.get("status") == "ok":
            examined = next((o for o in state.observations if o.step == review["verification_step"]), None)
            if examined is not None:
                review["final_analyst_choice"] = analyst_choice(answer, sources, examined)
        state.add_event(
            EventType.FINAL_RESULT,
            reason=answer,
            metadata={
                "outcome": outcome,
                "provenance": _provenance_summary(provenance),
                "declaration_status": (declaration or {}).get("status"),
            },
        )
        return True

    def _execute_and_verify(self, state: AnalysisState, tool_name: str, arguments: dict) -> None:
        """Run one tool call and check its result. A used-up retry budget does
        not end the run: no further retry of that kind is granted (and none is
        counted), the model is told so, and it may still take another route
        within ``max_steps``."""
        state.add_event(EventType.TOOL_STARTED, tool=tool_name)
        observation = self.executor.execute(state, tool_name, arguments)
        state.add_event(
            EventType.TOOL_COMPLETED,
            tool=tool_name,
            observation={"status": observation.status.value, "summary": observation.summary},
        )

        # Observation -> analysis state update (CLAUDE.md section 3).
        new_findings = update_after_observation(state, observation)
        state.add_event(
            EventType.STATE_UPDATED,
            tool=tool_name,
            metadata={
                "completed_actions": len(state.completed_actions),
                "new_findings": [f.description for f in new_findings],
                "subtask": state.current_subtask,
            },
        )

        if not self.config.verification_enabled:
            return

        state.add_event(EventType.VERIFICATION_STARTED, tool=tool_name)
        verification = self.verifier.verify(state, observation)
        state.record_verification(
            passed=verification.passed,
            reason=verification.reason,
            method=verification.method,
            evidence=verification.evidence,
            confidence=verification.confidence,
            outcome=verification.outcome,
            issues=verification.issues,
        )
        state.add_event(
            EventType.VERIFICATION_COMPLETED,
            tool=tool_name,
            verification={
                "status": verification.status,
                "outcome": verification.outcome,
                "reason": verification.reason,
                "method": verification.method,
            },
        )
        exposed = update_after_verification(state, verification)
        if exposed:
            state.add_event(
                EventType.STATE_UPDATED,
                tool=tool_name,
                metadata={"new_findings": [f.description for f in exposed], "from": "verification"},
            )

        # A step whose check failed must not leave its change to the working
        # dataset behind for later steps (RELIABILITY.md section 11). Unstable
        # and unchecked steps keep their change.
        if verification.outcome == OUTCOME_FAILURE:
            self._roll_back_data_change(state, tool_name, verification.reason)

        if not verification.blocks_answer:  # pass, pass (sensitivity disclosed), unable to check
            return
        if not self.config.revision_enabled:
            what = "failed" if verification.outcome == OUTCOME_FAILURE else "unstable"
            state.unresolved_questions.append(f"step {state.step_count}: verification {what}, revision disabled")
            return

        self._revise(state, verification)

    def _roll_back_data_change(self, state: AnalysisState, tool_name: str, reason: str) -> None:
        change = state.rollback_working_dataframe(reason)
        if change is None:
            return
        if state.completed_actions and state.completed_actions[-1].step == state.step_count:
            state.completed_actions[-1].verification_reason += (
                " The change this step made to the working dataset was undone; later steps read the dataset as it was before."
            )
        state.add_event(
            EventType.DATA_ROLLED_BACK,
            tool=tool_name,
            reason=reason,
            metadata={"rows_restored": change["rows_before"], "rows_discarded": change["rows_after"]},
        )

    def _revise(self, state: AnalysisState, verification):
        decision = self.reviser.decide(state, state.last_observation, verification)
        state.record_revision(
            trigger_reason=verification.reason,
            action=decision.strategy,
            should_retry=decision.should_retry,
            details=decision.reason,
            trigger=decision.trigger,
            budget=decision.budget,
        )
        state.add_event(
            EventType.REVISION_STARTED,
            action=decision.strategy,
            reason=decision.reason,
            metadata={"should_retry": decision.should_retry, "trigger": decision.trigger, "budget": decision.budget},
        )
        if not decision.should_retry:
            what = "a tool kept raising errors" if decision.budget == "tool_error" else (
                "the result stayed unstable" if verification.outcome == OUTCOME_UNSTABLE else "verification kept failing"
            )
            state.unresolved_questions.append(f"step {state.step_count}: {what}; no retries left ({decision.reason})")
        # Control returns to dynamic tool selection: the outer `run` loop's
        # next iteration calls `self.selector.select(state)` again, now
        # informed by the revision + failure just recorded in state.
        return decision

    def _best_effort_answer(self, state: AnalysisState) -> str:
        user_prompt = f"Summarize the best available answer to the task from this state:\n{state.summary_for_llm()}"
        try:
            return self.llm.complete("Provide a concise best-effort final answer given the analysis so far. "
                'End with one line "FINAL_ANSWER: <value>" holding only what the task asks for.', user_prompt)
        except Exception:  # noqa: BLE001 - never let answer synthesis crash the run
            return "No final answer could be produced; see unresolved_questions and failures in the trajectory."


def _unchecked_provenance(declared: list[int] | None) -> dict:
    """The provenance record of an answer no check ran on. The declaration is
    kept as what the model said; nothing was verified or inferred."""
    return {
        "declared_source_steps": list(declared) if declared else None,
        "verified_source_steps": [],
        "inferred_source_steps": [],
        "source_chain": [],
        "status": "not_checked",
        "reasons": [],
    }


def _provenance_summary(provenance: dict | None) -> dict:
    """The part of a provenance record that goes into the event log."""
    keys = ("declared_source_steps", "verified_source_steps", "inferred_source_steps", "source_chain", "status")
    return {k: (provenance or {}).get(k) for k in keys}


def _default_dataset_info(df: pd.DataFrame) -> dict:
    return {"n_rows": len(df), "n_columns": len(df.columns), "columns": {c: str(t) for c, t in df.dtypes.items()}}
