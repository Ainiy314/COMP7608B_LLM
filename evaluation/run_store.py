"""Saved runs: every run is written to disk with a summary of what happened in it.

Both the web API and the experiment runner call ``save_run``. One run is one
file, ``outputs/runs/<run_id>.json``, holding

* ``summary``  -- the tool sequence, which verification checks failed, what
  triggered each revision and what the agent did next, and (when the task has a
  ground truth) whether each answer was correct;
* ``response`` -- the run in the shape of ``AnalyzeResponse``, so the UI can
  show a saved run with the same timeline it uses for a live one.

``index.jsonl`` in the same directory has one summary per line, so listing runs
does not open every file.

The summary only restates what the trajectory log records. In particular it
separates the two reasons a revision starts -- a tool that raised an error, and
a check that rejected a result the tool did return -- because only the second
is verification-driven revision.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

from agent.trajectory import analysis_state_snapshot, build_trajectory, final_answer_summary
from evaluation.scoring import score_answer
from tools.visualization import REPO_ROOT

if TYPE_CHECKING:
    from agent.state import AnalysisState
    from evaluation.tasks import GroundTruth

RUNS_DIR_ENV = "RUNS_DIR"
"""Set this to store runs somewhere else (the tests point it at a temp directory)."""
DEFAULT_RUNS_DIR = REPO_ROOT / "outputs" / "runs"
INDEX_NAME = "index.jsonl"

# What started a revision.
TRIGGER_EXECUTION_ERROR = "execution_error"  # the tool raised an error
TRIGGER_RESULT_CHECK = "result_check"  # the tool returned a result and a check rejected it
TRIGGER_ANSWER_CHECK = "answer_check"  # a candidate final answer was rejected

# What the agent did next.
RESPONSE_SAME_CALL = "same_call_repeated"
RESPONSE_NEW_ARGUMENTS = "same_tool_new_arguments"
RESPONSE_DIFFERENT_TOOL = "different_tool"
RESPONSE_ANSWERED = "gave_answer"
RESPONSE_ENDED = "run_ended"

_ANSWER_PREVIEW_CHARS = 300


def runs_dir() -> Path:
    return Path(os.environ.get(RUNS_DIR_ENV) or DEFAULT_RUNS_DIR)


def artifact_url(local_path: str) -> str:
    return f"/artifacts/{Path(local_path).name}"


def run_payload(state: "AnalysisState", system: str, system_label: str) -> dict[str, Any]:
    """A finished run in the shape of ``AnalyzeResponse``."""
    log = state.to_log_dict()
    return {
        **log,
        "system": system,
        "system_label": system_label,
        "artifacts": [artifact_url(path) for obs in log["observations"] for path in obs.get("artifacts", [])],
        "answer": final_answer_summary(state),
        "trajectory": [step.to_dict() for step in build_trajectory(state, artifact_url)],
        "analysis_state": analysis_state_snapshot(state, artifact_url),
    }


def save_run(
    state: "AnalysisState",
    *,
    system: str,
    system_label: str = "",
    source: str,
    task_id: str | None = None,
    ground_truth: "GroundTruth | None" = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one run to ``runs_dir()`` and return its summary.

    ``source`` says where the run came from (``"ui"`` or ``"experiment"``).
    ``ground_truth`` is given when the task is a known evaluation task; the
    answers are then scored."""
    summary = summarize_run(state.to_log_dict(), ground_truth)
    saved_at = datetime.now(timezone.utc)
    run_id = f"{saved_at.strftime('%Y%m%d-%H%M%S')}-{_slug(task_id or 'adhoc')}-{_slug(system)}-{uuid.uuid4().hex[:6]}"
    summary = {
        "run_id": run_id,
        "saved_at": saved_at.isoformat(),
        "source": source,
        "system": system,
        "system_label": system_label or system,
        "task_id": task_id,
        **summary,
    }
    record = {"summary": summary, "response": payload or run_payload(state, system, system_label or system)}

    directory = runs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{run_id}.json").write_text(json.dumps(record, default=str), encoding="utf-8")
    with (directory / INDEX_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, default=str) + "\n")
    return summary


def list_runs() -> list[dict[str, Any]]:
    """Summaries of all saved runs, newest first."""
    index = runs_dir() / INDEX_NAME
    if not index.is_file():
        return []
    lines = [line for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in reversed(lines)]


def load_run(run_id: str) -> dict[str, Any] | None:
    """One saved run (``summary`` + ``response``), or ``None`` if there is none."""
    if _slug(run_id) != run_id:  # run ids are generated from this alphabet; anything else is not ours
        return None
    path = runs_dir() / f"{run_id}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(log: dict[str, Any], ground_truth: "GroundTruth | None" = None) -> dict[str, Any]:
    """What happened in a run, from its trajectory log (``AnalysisState.to_log_dict``)."""
    observations = sorted(log.get("observations", []), key=lambda o: o["step"])
    verifications = log.get("verifications", [])
    step_checks = {v["step"]: v for v in verifications if v.get("scope", "step") == "step"}
    answer_checks = {v["step"]: v for v in verifications if v.get("scope") == "final"}
    attempts = log.get("answer_attempts", [])

    steps = []
    for obs in observations:
        check = step_checks.get(obs["step"])
        steps.append(
            {
                "step": obs["step"],
                "tool": obs["tool_name"],
                "status": obs["status"],
                "verification": None if check is None else _VERIFICATION_LABEL[_outcome(check)],
                "outcome": None if check is None else _outcome(check),
                "failed_checks": [] if check is None or _outcome(check) != "failure" else _failed_checks(check),
            }
        )

    ordered = sorted(verifications, key=lambda v: v["step"])
    failures = [_check_entry(check) for check in ordered if _outcome(check) == "failure"]
    # Not failures: a result that depends on an unstated choice, and a check that could not be done.
    unstable = [_check_entry(check) for check in ordered if _outcome(check) == "unstable"]
    unable = [_check_entry(check) for check in ordered if _outcome(check) == "unable_to_check"]

    revisions = []
    for revision in log.get("revisions", []):
        step = revision["step"]
        failed_observation = next((o for o in observations if o["step"] == step), None)
        check = step_checks.get(step) if failed_observation else answer_checks.get(step)
        check = check or step_checks.get(step) or answer_checks.get(step)
        response, next_tool = _response_after(step, failed_observation, observations, attempts)
        revisions.append(
            {
                "step": step,
                "trigger": _trigger(check) if check else None,
                "outcome": _outcome(check) if check else None,
                "retry_granted": revision.get("should_retry", True),
                "budget": revision.get("budget") or None,
                "failed_checks": _failed_checks(check) if check else [],
                "reason": revision["trigger_reason"],
                "strategy_label": revision["action"],
                "response": response,
                "next_tool": next_tool,
                "went_back_to_earlier_tool": bool(
                    response == RESPONSE_DIFFERENT_TOOL
                    and next_tool in {o["tool_name"] for o in observations if o["step"] < step}
                ),
            }
        )

    scored = [_answer_entry(attempt, ground_truth) for attempt in attempts]
    accepted = [a for a in scored if a["accepted"]]
    final = (accepted or scored or [None])[-1]
    first_correct = scored[0]["correct"] if scored else None
    final_correct = final["correct"] if final else None

    return {
        "task": log.get("task", ""),
        "dataset": {k: log.get("dataset_info", {}).get(k) for k in ("n_rows", "n_columns")},
        "tools": [s["tool"] for s in steps],
        "steps": steps,
        "verification_failures": failures,
        "verification_unstable": unstable,
        "verification_unable_to_check": unable,
        "revisions": revisions,
        "answers": scored,
        "counts": {
            "tool_calls": len(steps),
            "tool_errors": sum(1 for s in steps if s["status"] != "success"),
            "verifications": len(verifications),
            "checks_failed": len(failures),
            "checks_unstable": len(unstable),
            "checks_unable_to_check": len(unable),
            "checks_pass_disclosed": sum(1 for v in verifications if _outcome(v) == "pass_disclosed"),
            "data_changes_rolled_back": sum(1 for c in log.get("working_frame_changes", []) if c.get("rolled_back")),
            "failures_execution_error": _count(failures, TRIGGER_EXECUTION_ERROR),
            "failures_result_check": _count(failures, TRIGGER_RESULT_CHECK),
            "failures_answer_check": _count(failures, TRIGGER_ANSWER_CHECK),
            "revisions": len(revisions),
            "revisions_execution_error": _count(revisions, TRIGGER_EXECUTION_ERROR),
            "revisions_result_check": _count(revisions, TRIGGER_RESULT_CHECK),
            "revisions_answer_check": _count(revisions, TRIGGER_ANSWER_CHECK),
            "answers_rejected": sum(1 for a in scored if not a["accepted"]),
            "llm_calls": (log.get("cost", {}).get("llm") or {}).get("calls"),
        },
        # The three ways the proposal says a revision may respond to a failure.
        "revision_behaviour": {
            "retried_with_different_parameters": any(r["response"] == RESPONSE_NEW_ARGUMENTS for r in revisions),
            "selected_alternative_tool": any(r["response"] == RESPONSE_DIFFERENT_TOOL for r in revisions),
            "went_back_to_earlier_tool": any(r["went_back_to_earlier_tool"] for r in revisions),
        },
        "verification_driven_revision": any(
            r["trigger"] in (TRIGGER_RESULT_CHECK, TRIGGER_ANSWER_CHECK) for r in revisions
        ),
        "final_answer": final,
        "scored": ground_truth is not None,
        "first_answer_correct": first_correct,
        "final_answer_correct": final_correct,
        "recovered": (first_correct is False and final_correct is True) if ground_truth is not None and scored else None,
    }


# Runs saved before check outcomes existed only have the two-valued flags.
_OUTCOME_FROM_VERIFIED = {True: "pass", False: "failure"}
_VERIFICATION_LABEL = {
    "pass": "passed",
    "pass_disclosed": "passed",
    "failure": "failed",
    "unstable": "unstable",
    "unable_to_check": "unable_to_check",
}


def _source_entry(provenance: dict[str, Any] | None) -> dict[str, Any]:
    """Where an answer comes from, as recorded. A run saved before provenance
    existed has no record: it is reported as ``not_recorded``, never as a
    declaration the model made."""
    if not provenance:
        return {"status": "not_recorded", "declared": None, "verified": [], "inferred": []}
    return {
        "status": provenance.get("status", "not_recorded"),
        "declared": provenance.get("declared_source_steps"),
        "verified": provenance.get("verified_source_steps") or [],
        "inferred": provenance.get("inferred_source_steps") or [],
    }


def _declaration_entry(declaration: dict[str, Any] | None) -> dict[str, Any]:
    """The analysis declaration as recorded: its status and whether the model
    declared anything. A run saved before declarations existed has no record,
    which is not the same as a model that declared nothing."""
    if not declaration:
        return {"status": "not_recorded", "declared": None, "reasons": []}
    return {
        "status": declaration.get("status", "not_recorded"),
        "declared": bool(declaration.get("declared")),
        "reasons": list(declaration.get("reasons") or []),
    }


def _outcome(check: dict[str, Any]) -> str:
    return check.get("outcome") or ("pass" if check.get("passed") else "failure")


def _check_entry(check: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": check["step"],
        "trigger": _trigger(check),
        "outcome": _outcome(check),
        "failed_checks": _failed_checks(check),
        "reason": check["reason"],
    }


def _failed_checks(check: dict[str, Any]) -> list[str]:
    return list((check.get("evidence") or {}).get("failed_checks") or [check.get("method", "")])


def _trigger(check: dict[str, Any]) -> str:
    if check.get("scope") == "final":
        return TRIGGER_ANSWER_CHECK
    return TRIGGER_EXECUTION_ERROR if "execution_status" in _failed_checks(check) else TRIGGER_RESULT_CHECK


def _response_after(
    step: int,
    failed_observation: dict[str, Any] | None,
    observations: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
) -> tuple[str, str | None]:
    """What the agent did after the failure at ``step``: its next tool call,
    compared with the call that failed."""
    following = next((o for o in observations if o["step"] > step), None)
    if following is None:
        answered = any(a["step"] > step or (a["step"] == step and a.get("accepted")) for a in attempts)
        return (RESPONSE_ANSWERED if answered else RESPONSE_ENDED), None
    tool = following["tool_name"]
    if failed_observation is None or failed_observation["tool_name"] != tool:
        return RESPONSE_DIFFERENT_TOOL if failed_observation else "continued_analysis", tool
    same_call = failed_observation.get("tool_input") == following.get("tool_input")
    return (RESPONSE_SAME_CALL if same_call else RESPONSE_NEW_ARGUMENTS), tool


def _answer_entry(attempt: dict[str, Any], ground_truth: "GroundTruth | None") -> dict[str, Any]:
    text = attempt.get("answer") or ""
    score = score_answer(ground_truth, text) if ground_truth is not None else None
    return {
        "step": attempt.get("step"),
        "answer": text if len(text) <= _ANSWER_PREVIEW_CHARS else text[:_ANSWER_PREVIEW_CHARS] + "...",
        "accepted": bool(attempt.get("accepted")),
        "verified": attempt.get("verified"),
        "outcome": attempt.get("outcome") or _OUTCOME_FROM_VERIFIED.get(attempt.get("verified"), "unchecked"),
        "source": _source_entry(attempt.get("provenance")),
        "declaration": _declaration_entry(attempt.get("declaration")),
        "origin": attempt.get("origin", "selector"),
        "correct": score.correct if score else None,
    }


def _count(entries: list[dict[str, Any]], trigger: str) -> int:
    return sum(1 for e in entries if e["trigger"] == trigger)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)
