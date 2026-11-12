"""Metrics over evaluation runs (CLAUDE.md section 14).

Every metric below is computed from recorded runs, and each definition is
explicit so it can be reviewed (DECISION[D7]):

* **Task success rate** -- fraction of auto-judgeable runs whose final answer
  is correct. A run that crashed counts as incorrect.
* **Result accuracy** -- mean graded score (0-1) of the final answer.
* **Recovery rate** -- among runs whose *first* candidate answer was wrong,
  the fraction whose *final* answer is right. Exact because every candidate
  answer is recorded and scored, not only the last.
* **Verification effectiveness (v1, kept for old summaries)** -- over candidate
  answers that were verified: ``detection_rate`` = P(flagged | answer wrong),
  ``false_alarm_rate`` = P(flagged | answer right), both read from the
  two-valued ``verified`` flag.
* **Answer alarms (v2)** -- the conclusion of the answer checks set against the
  answer's ground-truth label, failure / unstable / unable to check kept apart
  (``answer_alarms``).
* **Check outcomes** -- counts and rates of the five outcomes for returned
  answers (``answer_outcomes``, with the check pass rate) and for step checks
  (``step_check_outcomes``). A check pass rate is not an accuracy.
* **Source declarations** -- how often an answer named no source step.
* **Tool selection appropriateness** -- fraction of tool selections that fall
  in the task's ``valid_tools`` set (several tools may be valid). Descriptive
  only: Baseline 2's two tools are valid on every benchmark task, so it scores
  100% by construction. Use the next two metrics as evidence.
* **Capability coverage** -- among runs on tasks that require something (a
  chart, a statistical test), how often the record shows it was done.
  ``task_success_with_capabilities`` counts a run that skipped a requirement
  as incorrect, even when its answer needs manual review.
* **Strategy adaptation** -- after a setback, how often the next tool differed
  and how often the next step worked, split by setback kind.
* **Robustness** -- success on tasks with and without data quality conditions,
  and whether repeats of one task agree. The two task groups differ in more
  than data quality, so the gap is descriptive, not a causal effect.
* **Efficiency** -- per-run means of steps, tool calls, LLM calls, tokens and
  latency, plus cost per correct answer (verification costs are included,
  so a system that is more accurate but far more expensive shows it).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from agent.state import (
    ANSWER_UNCHECKED,
    OUTCOME_FAILURE,
    OUTCOME_PASS,
    OUTCOME_PASS_DISCLOSED,
    OUTCOME_UNABLE,
    OUTCOME_UNSTABLE,
    OUTCOMES_WORST_FIRST,
)
from evaluation.uncertainty import paired_difference, task_ci

METRICS_VERSION = 3
"""Written into every summary. Version 1 summaries (before 2026-10-11) have no
such key; their ``verification`` block is the v1 definition, which version 2
still reports unchanged next to the new blocks. Version 3 adds capability
coverage, strategy adaptation, robustness, scoring basis and task-level
confidence intervals; no earlier block changed."""

LEGACY_PASSED = "legacy_passed"
LEGACY_FLAGGED = "legacy_flagged"
NOT_RECOVERABLE = "not_recoverable"


@dataclass
class RunRecord:
    """Outcome of one system on one task (one repeat)."""

    task_id: str
    category: str
    system: str
    repeat: int
    seed: int
    valid_tools: list[str]
    attempts: list[dict[str, Any]] = field(default_factory=list)
    """Each candidate final answer: ``answer``, ``verified`` (True/False/None),
    ``accepted``, ``correct`` (True/False/None), ``accuracy``."""
    selected_tools: list[str] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    """Set if the run crashed; such a run counts as an incorrect answer."""
    trajectory: dict[str, Any] = field(default_factory=dict)
    required_capabilities: list[str] = field(default_factory=list)
    capabilities_met: list[str] = field(default_factory=list)
    data_quality_conditions: list[str] = field(default_factory=list)
    strategy_events: list[dict[str, Any]] = field(default_factory=list)
    rule_type: str = "explicit"
    """``"incomplete"`` when the question does not state its cleaning rules."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def final(self) -> dict[str, Any] | None:
        accepted = [a for a in self.attempts if a.get("accepted")]
        return (accepted or self.attempts or [None])[-1]

    @property
    def first(self) -> dict[str, Any] | None:
        return self.attempts[0] if self.attempts else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _ratio(numerator: int, denominator: int) -> float | None:
    """``None`` when there is nothing to divide by: an empty denominator is reported, not turned into 0."""
    return numerator / denominator if denominator else None


def _final_correct(run: RunRecord) -> bool | None:
    """``None`` = not auto-judgeable; a crashed run is a failure."""
    if run.final is None:
        return False if run.error else None
    return run.final.get("correct")


def task_success_rate(runs: list[RunRecord]) -> float | None:
    return _mean([1.0 if c else 0.0 for r in runs if (c := _final_correct(r)) is not None])


def result_accuracy(runs: list[RunRecord]) -> float | None:
    scores = []
    for run in runs:
        if run.final is None:
            if run.error:
                scores.append(0.0)
        elif run.final.get("accuracy") is not None:
            scores.append(float(run.final["accuracy"]))
    return _mean(scores)


def recovery_rate(runs: list[RunRecord]) -> dict[str, Any]:
    started_wrong = [r for r in runs if r.first is not None and r.first.get("correct") is False]
    recovered = [r for r in started_wrong if _final_correct(r)]
    return {
        "rate": len(recovered) / len(started_wrong) if started_wrong else None,
        "n_first_attempt_wrong": len(started_wrong),
        "n_recovered": len(recovered),
    }


def verification_effectiveness(runs: list[RunRecord]) -> dict[str, Any]:
    """Definition v1, kept unchanged so that summaries written before
    ``METRICS_VERSION`` 2 can be reproduced. It reads the two-valued
    ``verified`` flag, which lumps failure and unstable together and drops
    every answer whose flag is ``None``. Use ``answer_alarms`` instead."""
    judged = [a for r in runs for a in r.attempts if a.get("verified") is not None and a.get("correct") is not None]
    wrong = [a for a in judged if not a["correct"]]
    right = [a for a in judged if a["correct"]]
    return {
        "definition": "v1_verified_flag",
        "detection_rate": (sum(1 for a in wrong if a["verified"] is False) / len(wrong)) if wrong else None,
        "false_alarm_rate": (sum(1 for a in right if a["verified"] is False) / len(right)) if right else None,
        "n_wrong_answers": len(wrong),
        "n_right_answers": len(right),
    }


def answer_conclusion(attempt: dict[str, Any]) -> str:
    """How the checks ended for one recorded answer.

    A record that carries ``outcome`` is read as it is: one of the five check
    outcomes, or ``unchecked`` (no check ran on the answer). A record written
    before outcomes existed only has ``verified``; the five-way outcome cannot
    be recovered from it, so it gets a category of its own and is never
    counted as one of the five:

    * ``True``  -> ``legacy_passed`` (the checks of that time passed);
    * ``False`` -> ``legacy_flagged`` (they held the answer back; whether that
      would be failure or unstable today is unknown);
    * ``None``  -> ``not_recoverable``."""
    outcome = attempt.get("outcome")
    if outcome in OUTCOMES_WORST_FIRST or outcome == ANSWER_UNCHECKED:
        return outcome
    if outcome:
        return NOT_RECOVERABLE
    return {True: LEGACY_PASSED, False: LEGACY_FLAGGED}.get(attempt.get("verified"), NOT_RECOVERABLE)


def _outcome_distribution(conclusions: list[str]) -> dict[str, Any]:
    """Counts of the five outcomes and their rates over ``n_checked`` (the
    items a check ran on and that carry one of the five outcomes)."""
    counts = {name: conclusions.count(name) for name in OUTCOMES_WORST_FIRST}
    n_checked = sum(counts.values())
    n_passed = counts[OUTCOME_PASS] + counts[OUTCOME_PASS_DISCLOSED]
    return {
        "n_checked": n_checked,
        "counts": counts,
        "rates": {name: _ratio(count, n_checked) for name, count in counts.items()},
        "check_pass_rate": _ratio(n_passed, n_checked),
        "unable_to_check_rate": _ratio(counts[OUTCOME_UNABLE], n_checked),
        "pass_disclosed_rate": _ratio(counts[OUTCOME_PASS_DISCLOSED], n_checked),
        "pass_disclosed_share_of_passes": _ratio(counts[OUTCOME_PASS_DISCLOSED], n_passed),
    }


def answer_outcomes(runs: list[RunRecord]) -> dict[str, Any]:
    """How the answer checks ended for the answer each run returned
    (``RunRecord.final``: the accepted answer, one per run).

    Every rate has the same denominator, ``n_checked``: returned answers that
    carry one of the five outcomes. Left out of it, and counted separately:

    * ``n_unchecked``       -- no check ran (verification off, the no-tools
      baseline, an answer synthesized when the steps ran out). This is not
      ``unable_to_check``, which means a check ran and could not conclude;
    * ``n_legacy_passed`` / ``n_legacy_flagged`` / ``n_not_recoverable`` --
      records without an outcome (see ``answer_conclusion``);
    * ``n_no_answer``       -- runs that returned nothing (crashed).

    ``check_pass_rate`` = (pass + pass_disclosed) / n_checked. It says how
    often the checks found nothing; it is not an accuracy."""
    finals = [run.final for run in runs]
    conclusions = [answer_conclusion(a) for a in finals if a is not None]
    return {
        "n_runs": len(runs),
        "n_no_answer": sum(1 for a in finals if a is None),
        "n_unchecked": conclusions.count(ANSWER_UNCHECKED),
        "n_legacy_passed": conclusions.count(LEGACY_PASSED),
        "n_legacy_flagged": conclusions.count(LEGACY_FLAGGED),
        "n_not_recoverable": conclusions.count(NOT_RECOVERABLE),
        **_outcome_distribution(conclusions),
    }


def step_check_outcomes(runs: list[RunRecord]) -> dict[str, Any]:
    """How the step checks ended, over every step-level check in the stored
    trajectories (one per verified tool call).

    The denominator of every rate is ``n_checked``: step checks that carry
    one of the five outcomes. A step check recorded before outcomes existed
    only says passed / not passed; those are counted in
    ``n_legacy_passed`` / ``n_legacy_not_passed`` and enter no rate. A tool
    call no check ran on (verification off) leaves no check record, so it is
    not in any count here. ``n_runs_without_trajectory`` are runs whose
    record has no trajectory (crashed, or built by hand)."""
    with_outcome: list[str] = []
    legacy_passed = legacy_not_passed = 0
    for run in runs:
        for check in (run.trajectory or {}).get("verifications", []):
            if check.get("scope", "step") != "step":
                continue
            if check.get("outcome") in OUTCOMES_WORST_FIRST:
                with_outcome.append(check["outcome"])
            elif check.get("passed"):
                legacy_passed += 1
            else:
                legacy_not_passed += 1
    return {
        "n_runs_without_trajectory": sum(1 for run in runs if not run.trajectory),
        "n_legacy_passed": legacy_passed,
        "n_legacy_not_passed": legacy_not_passed,
        **_outcome_distribution(with_outcome),
    }


def answer_alarms(runs: list[RunRecord]) -> dict[str, Any]:
    """Definition v2 of verification effectiveness: what the answer checks
    concluded, set against whether the answer was right.

    Three things are kept apart:

    * the **conclusion** of the checks on a candidate answer (``answer_conclusion``);
    * whether that conclusion is an **alarm**: only ``failure`` and
      ``unstable`` are, the two outcomes that hold an answer back. They are
      reported separately as well as together. ``unable_to_check`` is not an
      alarm and not a pass: it stays in the denominator and has its own rate;
    * the **label**: ``correct`` from scoring the answer against the task's
      ground truth, which the agent never sees. An answer without a label
      (a ``manual`` task) is listed under ``unlabelled`` and enters no rate.

    For each label the denominator is ``n_checked``: candidate answers with
    that label that carry one of the five outcomes. Unchecked answers and
    records without an outcome are in ``conclusions`` but in no rate.

    Limits: the label is about the answer only. No intermediate result is
    labelled right or wrong, so nothing here says whether a *step* check
    caught a wrong intermediate result (``step_labels_available``). And an
    alarm on a wrong answer does not show the check noticed *what* was wrong."""
    groups: dict[str, list[str]] = {"wrong": [], "right": [], "unlabelled": []}
    for run in runs:
        for attempt in run.attempts:
            correct = attempt.get("correct")
            label = "unlabelled" if correct is None else ("right" if correct else "wrong")
            groups[label].append(answer_conclusion(attempt))

    def block(conclusions: list[str], rates: bool) -> dict[str, Any]:
        names = (*OUTCOMES_WORST_FIRST, ANSWER_UNCHECKED, LEGACY_PASSED, LEGACY_FLAGGED, NOT_RECOVERABLE)
        counted = {name: conclusions.count(name) for name in names if name in conclusions}
        result: dict[str, Any] = {"n_answers": len(conclusions), "conclusions": counted}
        if not rates:
            return result
        n_checked = sum(conclusions.count(name) for name in OUTCOMES_WORST_FIRST)
        n_failure, n_unstable = conclusions.count(OUTCOME_FAILURE), conclusions.count(OUTCOME_UNSTABLE)
        n_passed = conclusions.count(OUTCOME_PASS) + conclusions.count(OUTCOME_PASS_DISCLOSED)
        return {
            **result,
            "n_checked": n_checked,
            "alarm_rate": _ratio(n_failure + n_unstable, n_checked),
            "failure_rate": _ratio(n_failure, n_checked),
            "unstable_rate": _ratio(n_unstable, n_checked),
            "unable_to_check_rate": _ratio(conclusions.count(OUTCOME_UNABLE), n_checked),
            "pass_rate": _ratio(n_passed, n_checked),
        }

    return {
        "definition": "v2_outcomes",
        "wrong_answers": block(groups["wrong"], rates=True),
        "right_answers": block(groups["right"], rates=True),
        "unlabelled": block(groups["unlabelled"], rates=False),
        "step_labels_available": False,
    }


def source_declarations(runs: list[RunRecord]) -> dict[str, Any]:
    """How often the model said which steps its answer rests on, and what the
    provenance check made of it. Counted over the answers the model itself
    proposed and that carry a provenance record: a best-effort answer
    synthesized when the step budget ran out can declare nothing, and a run
    recorded before provenance existed has no record.

    A high missing rate matters because an answer that declares no source is
    returned as "source undetermined" without being held back."""
    proposed = [
        a
        for r in runs
        for a in r.attempts
        if a.get("source_declared") is not None and a.get("origin", "selector") == "selector"
    ]
    declared = [a for a in proposed if a["source_declared"]]
    statuses: dict[str, int] = {}
    for attempt in proposed:
        status = attempt.get("source_status") or "not_recorded"
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "n_answers": len(proposed),
        "n_declared": len(declared),
        "declaration_missing_rate": (1 - len(declared) / len(proposed)) if proposed else None,
        "source_status_counts": dict(sorted(statuses.items())),
    }


def analysis_declarations(runs: list[RunRecord]) -> dict[str, Any]:
    """How often the model described how its answer was computed, and what the
    declaration check made of it. Same population as ``source_declarations``:
    the answers the model itself proposed that carry a declaration record (a
    best-effort answer synthesized when the steps ran out cannot declare
    anything, and a run recorded before declarations existed has no record).

    ``declaration_missing_rate`` = answers with no usable ``analysis`` /
    ``n_answers``. The status counts are of the declaration status, a field
    separate from the check outcome: ``consistent`` does not mean the answer
    is correct, and ``unverifiable`` / ``missing`` are neither a pass nor a
    failure."""
    proposed = [
        a
        for r in runs
        for a in r.attempts
        if a.get("analysis_declared") is not None and a.get("origin", "selector") == "selector"
    ]
    declared = [a for a in proposed if a["analysis_declared"]]
    statuses: dict[str, int] = {}
    for attempt in proposed:
        status = attempt.get("declaration_status") or "not_recorded"
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "n_answers": len(proposed),
        "n_declared": len(declared),
        "declaration_missing_rate": (1 - len(declared) / len(proposed)) if proposed else None,
        "declaration_status_counts": dict(sorted(statuses.items())),
    }


def tool_selection_appropriateness(runs: list[RunRecord]) -> dict[str, Any]:
    selections = [(tool, run.valid_tools) for run in runs if run.valid_tools for tool in run.selected_tools]
    appropriate = sum(1 for tool, valid in selections if tool in valid)
    return {
        "rate": appropriate / len(selections) if selections else None,
        "n_selections": len(selections),
    }


def _success_with_capabilities(run: RunRecord) -> bool | None:
    if set(run.required_capabilities) - set(run.capabilities_met):
        return False
    return _final_correct(run)


def capability_coverage(runs: list[RunRecord]) -> dict[str, Any]:
    required = [run for run in runs if run.required_capabilities]
    met = [run for run in required if set(run.required_capabilities) <= set(run.capabilities_met)]
    by_capability: dict[str, dict[str, Any]] = {}
    for capability in sorted({c for run in required for c in run.required_capabilities}):
        needing = [run for run in required if capability in run.required_capabilities]
        done = sum(1 for run in needing if capability in run.capabilities_met)
        by_capability[capability] = {"rate": _ratio(done, len(needing)), "n_runs": len(needing)}
    return {"rate": _ratio(len(met), len(required)), "n_runs": len(required), "by_capability": by_capability}


def strategy_adaptation(runs: list[RunRecord]) -> dict[str, Any]:
    def block(events: list[dict[str, Any]]) -> dict[str, Any]:
        followed = [e for e in events if e.get("switched") is not None]
        switched = [e for e in followed if e["switched"]]
        stayed = [e for e in followed if not e["switched"]]
        return {
            "n_setbacks": len(events),
            "n_followed": len(followed),
            "switch_rate": _ratio(len(switched), len(followed)),
            "next_ok_after_switch": _ratio(sum(1 for e in switched if e["next_ok"]), len(switched)),
            "next_ok_after_same_tool": _ratio(sum(1 for e in stayed if e["next_ok"]), len(stayed)),
        }

    events = [event for run in runs for event in run.strategy_events]
    return {
        "tool_error": block([e for e in events if e.get("kind") == "tool_error"]),
        "check": block([e for e in events if e.get("kind") == "check"]),
    }


def robustness(runs: list[RunRecord]) -> dict[str, Any]:
    def success(group: list[RunRecord]) -> float | None:
        judged = [c for c in map(_final_correct, group) if c is not None]
        return _ratio(sum(judged), len(judged))

    with_issues = success([r for r in runs if r.data_quality_conditions])
    clean = success([r for r in runs if not r.data_quality_conditions])

    by_task: dict[str, set[bool]] = defaultdict(set)
    n_repeats: dict[str, int] = defaultdict(int)
    for run in runs:
        correct = _final_correct(run)
        if correct is not None:
            by_task[run.task_id].add(correct)
            n_repeats[run.task_id] += 1
    repeated = [task for task, n in n_repeats.items() if n >= 2]
    return {
        "success_with_quality_issues": with_issues,
        "success_without_quality_issues": clean,
        "gap": None if with_issues is None or clean is None else clean - with_issues,
        "repeat_agreement": _ratio(sum(1 for task in repeated if len(by_task[task]) == 1), len(repeated)),
        "n_repeated_tasks": len(repeated),
    }


def scoring_basis(runs: list[RunRecord]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for run in runs:
        if run.final is not None and run.final.get("score_basis"):
            counts[run.final["score_basis"]] += 1
    return dict(counts)


def _tokens(run: RunRecord) -> float | None:
    if not run.cost:
        return None
    llm = run.cost.get("llm", {})
    return float(llm.get("prompt_tokens", 0) + llm.get("completion_tokens", 0))


def _latency(run: RunRecord) -> float | None:
    if not run.cost:
        return None
    return float(run.cost.get("llm", {}).get("latency_ms", 0.0)) + float(run.cost.get("tool_latency_ms", 0.0))


def confidence_intervals(runs: list[RunRecord]) -> dict[str, Any]:
    return {
        "unit": "task",
        "task_success": task_ci(runs, _final_correct),
        "task_success_with_capabilities": task_ci(runs, _success_with_capabilities),
        "tokens": task_ci(runs, _tokens),
        "latency_ms": task_ci(runs, _latency),
    }


PLANNED_COMPARISONS = [
    ("tools", "no_tools", "fixed_no_verification"),
    ("dynamic_selection", "fixed_no_verification", "dynamic_no_verification"),
    ("checks", "dynamic_no_verification", "dynamic_verification_no_revision"),
    ("revision", "dynamic_verification_no_revision", "full_system"),
    ("whole_system", "dynamic_no_verification", "full_system"),
    # Round 4 (report section 6.4, fixed before the round-4 formal run). Computed only when both systems ran.
    ("verification_v4", "dynamic_no_verification", "full_system_v4_auto"),
    ("review_v4", "full_system_v4_no_review", "full_system_v4_auto"),
    ("fixed_verification_v4", "fixed_no_verification", "fixed_verification_v4"),
    # Round 5 (docs/evaluation/ROUND5_PREREG.md). The instruction comparisons pair the 8 rule-incomplete tasks only.
    ("verification_v5", "dynamic_no_verification", "full_system_v5"),
    ("instruction_removed_b3", "dynamic_no_verification", "dynamic_no_verification_noinstr"),
    ("instruction_removed_b4", "full_system_v5", "full_system_v5_noinstr"),
]
"""The comparisons fixed before any result is seen. Each changes one thing,
except ``whole_system``, which asks whether checks and revision together help."""


def paired_comparisons(runs: list[RunRecord]) -> dict[str, Any]:
    present = {run.system for run in runs}
    measures = {
        "task_success": _final_correct,
        "task_success_with_capabilities": _success_with_capabilities,
        "tokens": _tokens,
        "latency_ms": _latency,
    }
    return {
        name: {
            "baseline": baseline,
            "treatment": treatment,
            **{label: paired_difference(runs, baseline, treatment, value) for label, value in measures.items()},
        }
        for name, baseline, treatment in PLANNED_COMPARISONS
        if baseline in present and treatment in present
    }


def efficiency(runs: list[RunRecord]) -> dict[str, Any]:
    def per_run(extract: Callable[[RunRecord], float]) -> float | None:
        return _mean([extract(r) for r in runs if r.cost])

    def tokens(r: RunRecord) -> float:
        llm = r.cost.get("llm", {})
        return float(llm.get("prompt_tokens", 0) + llm.get("completion_tokens", 0))

    def latency(r: RunRecord) -> float:
        return float(r.cost.get("llm", {}).get("latency_ms", 0.0)) + float(r.cost.get("tool_latency_ms", 0.0))

    n_correct = sum(1 for r in runs if _final_correct(r))
    total_tokens = sum(tokens(r) for r in runs if r.cost)
    total_tool_calls = sum(r.cost.get("tool_calls", 0) for r in runs if r.cost)
    return {
        "mean_steps": per_run(lambda r: float(r.cost.get("steps", 0))),
        "mean_tool_calls": per_run(lambda r: float(r.cost.get("tool_calls", 0))),
        "mean_llm_calls": per_run(lambda r: float(r.cost.get("llm", {}).get("calls", 0))),
        "mean_tokens": per_run(tokens),
        "mean_latency_ms": per_run(latency),
        "tokens_per_correct_answer": total_tokens / n_correct if n_correct else None,
        "tool_calls_per_correct_answer": total_tool_calls / n_correct if n_correct else None,
    }


def summarize(runs: list[RunRecord]) -> dict[str, Any]:
    return {
        "metrics_version": METRICS_VERSION,
        "n_runs": len(runs),
        "n_crashed": sum(1 for r in runs if r.error),
        "n_needs_manual_review": sum(1 for r in runs if r.final is not None and r.final.get("correct") is None),
        "task_success_rate": task_success_rate(runs),
        "result_accuracy": result_accuracy(runs),
        "recovery": recovery_rate(runs),
        "verification": verification_effectiveness(runs),
        "answer_outcomes": answer_outcomes(runs),
        "step_check_outcomes": step_check_outcomes(runs),
        "answer_alarms": answer_alarms(runs),
        "sources": source_declarations(runs),
        "analysis_declarations": analysis_declarations(runs),
        "tool_selection": tool_selection_appropriateness(runs),
        "capabilities": capability_coverage(runs),
        "strategy_adaptation": strategy_adaptation(runs),
        "robustness": robustness(runs),
        "scoring_basis": scoring_basis(runs),
        "confidence_intervals": confidence_intervals(runs),
        "efficiency": efficiency(runs),
    }


def summarize_by(runs: list[RunRecord], key: Callable[[RunRecord], str] = lambda r: r.system) -> dict[str, dict[str, Any]]:
    """Summaries per group, e.g. per system (default) or per ``r.category``."""
    groups: dict[str, list[RunRecord]] = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return {name: summarize(group) for name, group in groups.items()}
