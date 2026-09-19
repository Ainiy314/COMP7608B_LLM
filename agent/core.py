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

from agent.events import EventType
from agent.executor import ToolExecutor
from agent.llm import LLMInterface
from agent.revision import Reviser
from agent.selector import FixedSequenceSelector, SelectorProtocol, ToolSelector
from agent.state import AnalysisState
from agent.state_update import update_after_observation, update_after_verification
from agent.understanding import TaskUnderstander
from agent.verifier import Verifier
from tools.registry import ToolRegistry

ToolSelectionMode = Literal["dynamic", "fixed"]

_MAX_STEPS_DEFAULT = 8
_MAX_REVISIONS_DEFAULT = 2


@dataclass
class AgentConfig:
    max_steps: int = _MAX_STEPS_DEFAULT
    max_revisions: int = _MAX_REVISIONS_DEFAULT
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
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.config = config or AgentConfig()
        self.selector = selector or self._default_selector()
        self.executor = executor or ToolExecutor(self.tools)
        self.verifier = verifier or Verifier(disabled=set(self.config.disabled_verification_checks))
        self.reviser = reviser or Reviser(max_revisions=self.config.max_revisions)
        self.understander = understander or TaskUnderstander(self.llm)

    def _default_selector(self) -> SelectorProtocol:
        if self.config.tool_selection_mode == "fixed":
            if not self.config.fixed_tool_sequence:
                raise ValueError(
                    "tool_selection_mode='fixed' needs a non-empty fixed_tool_sequence "
                    "(an experimental-design decision, see DECISIONS.md D1)"
                )
            fill_llm = self.llm if self.config.fixed_fill_arguments_with_llm else None
            return FixedSequenceSelector(list(self.config.fixed_tool_sequence), llm=fill_llm, registry=self.tools)
        return ToolSelector(self.llm, self.tools)

    def run(self, task: str, dataframe: pd.DataFrame, dataset_info: dict | None = None) -> AnalysisState:
        usage_before = self.llm.usage.snapshot()
        state = self._run(task, dataframe, dataset_info)
        state.llm_usage = self.llm.usage.delta(usage_before).to_dict()
        return state

    def _run(self, task: str, dataframe: pd.DataFrame, dataset_info: dict | None) -> AnalysisState:
        state = AnalysisState(
            task=task,
            dataframe=dataframe,
            dataset_info=dataset_info or _default_dataset_info(dataframe),
        )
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
        self._accept_answer(state, self._best_effort_answer(state), verified=None, origin="max_steps")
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
        if not self.config.verification_enabled:
            return self._accept_answer(state, answer, verified=None)

        state.add_event(EventType.VERIFICATION_STARTED, action="final_answer")
        verification = self.verifier.verify_final(state, answer)
        state.record_verification(
            passed=verification.passed,
            reason=verification.reason,
            method=verification.method,
            evidence=verification.evidence,
            confidence=verification.confidence,
            scope="final",
        )
        state.add_event(
            EventType.VERIFICATION_COMPLETED,
            action="final_answer",
            verification={"status": verification.status, "reason": verification.reason, "method": verification.method},
        )
        if verification.passed:
            return self._accept_answer(state, answer, verified=True, reason=verification.reason)

        if not self.config.revision_enabled:
            state.unresolved_questions.append(
                f"step {state.step_count}: final answer failed verification, revision disabled ({verification.reason})"
            )
            return self._accept_answer(state, answer, verified=False, reason=verification.reason)

        if self._revise(state, verification).should_retry:
            state.record_answer_attempt(answer, verified=False, verification_reason=verification.reason, accepted=False)
            return False
        return self._accept_answer(state, answer, verified=False, reason=verification.reason)

    def _accept_answer(
        self, state: AnalysisState, answer: str, verified: bool | None, reason: str = "", origin: str = "selector"
    ) -> bool:
        state.record_answer_attempt(answer, verified=verified, verification_reason=reason, accepted=True, origin=origin)
        state.final_answer = answer
        state.add_event(EventType.FINAL_RESULT, reason=answer)
        return True

    def _execute_and_verify(self, state: AnalysisState, tool_name: str, arguments: dict) -> None:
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
        )
        state.add_event(
            EventType.VERIFICATION_COMPLETED,
            tool=tool_name,
            verification={"status": verification.status, "reason": verification.reason, "method": verification.method},
        )
        exposed = update_after_verification(state, verification)
        if exposed:
            state.add_event(
                EventType.STATE_UPDATED,
                tool=tool_name,
                metadata={"new_findings": [f.description for f in exposed], "from": "verification"},
            )

        if verification.passed or not self.config.revision_enabled:
            if not verification.passed:
                state.unresolved_questions.append(f"step {state.step_count}: verification failed, revision disabled")
            return

        self._revise(state, verification)

    def _revise(self, state: AnalysisState, verification):
        decision = self.reviser.decide(state, state.last_observation, verification)
        state.record_revision(
            trigger_reason=verification.reason,
            action=decision.strategy,
            should_retry=decision.should_retry,
            details=decision.reason,
        )
        state.add_event(
            EventType.REVISION_STARTED,
            action=decision.strategy,
            reason=decision.reason,
            metadata={"should_retry": decision.should_retry},
        )
        if not decision.should_retry:
            state.unresolved_questions.append(
                f"step {state.step_count}: verification kept failing after {state.revision_count} revisions"
            )
        # Control returns to dynamic tool selection: the outer `run` loop's
        # next iteration calls `self.selector.select(state)` again, now
        # informed by the revision + failure just recorded in state.
        return decision

    def _best_effort_answer(self, state: AnalysisState) -> str:
        user_prompt = f"Summarize the best available answer to the task from this state:\n{state.summary_for_llm()}"
        try:
            return self.llm.complete("Provide a concise best-effort final answer given the analysis so far.", user_prompt)
        except Exception:  # noqa: BLE001 - never let answer synthesis crash the run
            return "No final answer could be produced; see unresolved_questions and failures in the trajectory."


def _default_dataset_info(df: pd.DataFrame) -> dict:
    return {"n_rows": len(df), "n_columns": len(df.columns), "columns": {c: str(t) for c, t in df.dtypes.items()}}
