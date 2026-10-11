"""Offline re-check of the answers in the saved runs with the provenance check (no LLM calls, no tokens).

The saved runs were recorded before answers declared their source steps, so
each recorded answer is judged twice, and the two results are kept apart:

* ``as recorded``  -- with no declaration, exactly as the run was saved. Under
  the current rules such an answer is "unable to check" (source undetermined).
* ``if inferred``  -- as if the model had declared the steps that number
  matching suggests. **These steps are inferred by this script, not declared
  by the model**; the result shows what the chain rules would do, nothing more.

    python scripts/replay_provenance.py                 # table + totals
    python scripts/replay_provenance.py --json out.json # also write every row

The saved runs are only read. Nothing is written to ``outputs/runs/``. Tool
calls are re-executed with the real tools (plots are skipped), and the step
checks are today's, so a step may carry a different outcome than the one
recorded (see ``scripts/replay_verification.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent.executor import ToolExecutor  # noqa: E402
from agent.provenance import infer_candidate_steps  # noqa: E402
from agent.state import BLOCKING_OUTCOMES, OUTCOME_FAILURE, AnalysisState  # noqa: E402
from agent.verifier import Verifier  # noqa: E402
from tools.registry import ToolRegistry, default_tools  # noqa: E402

RUNS_DIR = REPO_ROOT / "outputs" / "runs"
DATASET = REPO_ROOT / "data" / "dirty_sales.csv"


def recheck(saved: dict, raw: pd.DataFrame) -> list[dict]:
    """One row per recorded answer attempt."""
    response, summary = saved["response"], saved["summary"]
    state = AnalysisState(task=response.get("task", ""), dataframe=raw.copy(), dataset_info=response.get("dataset_info", {}))
    executor, verifier = ToolExecutor(ToolRegistry(default_tools())), Verifier()
    observations = sorted(response.get("observations", []), key=lambda o: o["step"])
    recorded_checks = {v["step"]: v for v in response.get("verifications", []) if v.get("scope") == "final"}
    scored = summary.get("answers", [])

    rows, done = [], 0
    for index, attempt in enumerate(response.get("answer_attempts", [])):
        limit = attempt["step"] + (1 if attempt.get("origin") == "max_steps" else 0)
        while done < len(observations) and observations[done]["step"] < limit:
            obs = observations[done]
            done += 1
            if obs["tool_name"] == "visualization":  # writes an image file; returns no number
                continue
            state.step_count = obs["step"]
            observation = executor.execute(state, obs["tool_name"], dict(obs["tool_input"]))
            check = verifier.verify(state, observation)
            state.record_verification(
                check.passed, check.reason, check.method, check.evidence, check.confidence, outcome=check.outcome, issues=check.issues
            )
            if check.outcome == OUTCOME_FAILURE:
                state.rollback_working_dataframe(check.reason)

        answer = attempt.get("answer") or ""
        as_recorded = verifier.verify_final(state, answer, None)
        inferred = infer_candidate_steps(state, answer)
        if_inferred = verifier.verify_final(state, answer, inferred or None)
        before = recorded_checks.get(attempt["step"], {})
        rows.append(
            {
                "task_id": summary.get("task_id"),
                "step": attempt["step"],
                "origin": attempt.get("origin", "selector"),
                "correct": scored[index]["correct"] if index < len(scored) else None,
                "recorded_accepted": bool(attempt.get("accepted")),
                "recorded_verified": attempt.get("verified"),
                "recorded_method": before.get("method"),
                "recorded_reason": before.get("reason", ""),
                "as_recorded_outcome": as_recorded.outcome,
                "inferred_source_steps": inferred,  # inferred by this script, never declared by the model
                "if_inferred_outcome": if_inferred.outcome,
                "if_inferred_method": if_inferred.method,
                "if_inferred_reason": if_inferred.reason,
                "if_inferred_chain": (if_inferred.evidence.get("provenance") or {}).get("source_chain", []),
            }
        )
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", help="write every row to this file (outside outputs/runs)")
    args = parser.parse_args()

    raw = pd.read_csv(DATASET)
    rows: list[dict] = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["summary"].get("source") == "experiment":
            rows.extend(recheck(saved, raw))

    flag = {True: "pass", False: "FAIL", None: "none"}
    print(f"{len(rows)} recorded answer attempts in {len({r['task_id'] for r in rows})} runs\n")
    print(f"{'task':5} {'step':4} {'ok':3} {'recorded':17} {'as recorded':16} {'inferred':9} {'if inferred':16} chain")
    for r in rows:
        recorded = f"{flag[r['recorded_verified']]}/{'returned' if r['recorded_accepted'] else 'rejected'}"
        print(
            f"{r['task_id']:5} {r['step']:<4} {'Y' if r['correct'] else 'N':3} {recorded:17} {r['as_recorded_outcome']:16} "
            f"{str(r['inferred_source_steps']):9} {r['if_inferred_outcome']:16} {r['if_inferred_chain']}"
        )

    was_rejected = [r for r in rows if r["recorded_verified"] is False]
    print(f"\nAnswers that failed the old answer checks: {len(was_rejected)}")
    for r in was_rejected:
        print(f"  {r['task_id']} step {r['step']} ({'correct' if r['correct'] else 'wrong'}) old: {r['recorded_method']}: {r['recorded_reason'][:110]}")
        print(f"      if inferred {r['inferred_source_steps']}: {r['if_inferred_outcome']} -- {r['if_inferred_reason'][:150]}")

    blocked_now = [r for r in rows if r["if_inferred_outcome"] in BLOCKING_OUTCOMES]
    print(f"\nAnswers held back if the inferred steps were the declared source: {len(blocked_now)}")
    for r in blocked_now:
        print(f"  {r['task_id']} step {r['step']} ({'correct' if r['correct'] else 'wrong'}; old: {flag[r['recorded_verified']]}) "
              f"{r['if_inferred_outcome']} [{r['if_inferred_method']}] {r['if_inferred_reason'][:170]}")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["if_inferred_outcome"]] = counts.get(r["if_inferred_outcome"], 0) + 1
    print(f"\nAs recorded (no declaration): {sorted({r['as_recorded_outcome'] for r in rows})}")
    print(f"If inferred: {dict(sorted(counts.items()))}")

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
