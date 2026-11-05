"""Offline re-check of the saved runs with the current verifier (no LLM calls, no tokens).

For every saved real run in ``outputs/runs/`` this script replays the recorded
tool calls in order with the real tools, runs today's step checks on each
result, and compares the outcome with what was recorded when the run happened.
It shows what a change to the checks does to runs that already exist.

    python scripts/replay_verification.py

Limits: the agent's decisions are not replayed, only its recorded calls. A
change that alters the data later steps read (the rollback of a failed step)
is applied here too, so a later step may give a different result than the one
recorded; such steps are listed as ``result differs``.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent.executor import ToolExecutor  # noqa: E402
from agent.state import OUTCOME_FAILURE, AnalysisState  # noqa: E402
from agent.verifier import Verifier  # noqa: E402
from tools.registry import ToolRegistry, default_tools  # noqa: E402

RUNS_DIR = REPO_ROOT / "outputs" / "runs"
DATASET = REPO_ROOT / "data" / "dirty_sales.csv"
_VOLATILE_KEYS = {"path", "artifact", "artifacts", "file"}
# Diagnostics about a computation, not part of its result (RELIABILITY.md 7.2).
# Runs saved before they existed do not have them.
_DIAGNOSTIC_KEYS = {"premises"}


def recorded_outcome(check: dict) -> str:
    return check.get("outcome") or ("pass" if check.get("passed") else "failure")


def _comparable(data: dict) -> str:
    skip = _VOLATILE_KEYS | _DIAGNOSTIC_KEYS
    return json.dumps({k: v for k, v in data.items() if k not in skip}, sort_keys=True, default=str)


def recheck(saved: dict, raw: pd.DataFrame) -> list[dict]:
    """One row per recorded tool call: the recorded and the re-computed outcome."""
    response = saved["response"]
    recorded = {v["step"]: v for v in response.get("verifications", []) if v.get("scope", "step") == "step"}
    state = AnalysisState(task=response.get("task", ""), dataframe=raw.copy(), dataset_info=response.get("dataset_info", {}))
    executor, verifier = ToolExecutor(ToolRegistry(default_tools())), Verifier()

    rows = []
    for obs in sorted(response.get("observations", []), key=lambda o: o["step"]):
        if obs["tool_name"] == "visualization":  # writes an image file and never changes the data
            continue
        state.step_count = obs["step"]
        observation = executor.execute(state, obs["tool_name"], dict(obs["tool_input"]))
        check = verifier.verify(state, observation)
        state.record_verification(
            check.passed, check.reason, check.method, check.evidence, check.confidence, outcome=check.outcome, issues=check.issues
        )
        rolled_back = check.outcome == OUTCOME_FAILURE and state.rollback_working_dataframe(check.reason) is not None
        before = recorded.get(obs["step"])
        rows.append(
            {
                "task_id": saved["summary"].get("task_id"),
                "step": obs["step"],
                "tool": obs["tool_name"],
                "recorded": recorded_outcome(before) if before else None,
                "recorded_method": before.get("method") if before else None,
                "now": check.outcome,
                "now_method": check.method,
                "reason": check.reason,
                "rolled_back": rolled_back,
                "result_differs": obs["status"] == observation.status.value == "success"
                and _comparable(obs["data"]) != _comparable(observation.data),
            }
        )
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raw = pd.read_csv(DATASET)
    rows: list[dict] = []
    skipped = 0
    for path in sorted(RUNS_DIR.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["summary"].get("source") != "experiment":  # web runs may use another dataset
            skipped += 1
            continue
        rows.extend(recheck(saved, raw))
    if skipped:
        print(f"skipped {skipped} run(s) that are not experiment runs")

    print(f"{len(rows)} recorded tool calls re-checked\n")
    print("recorded -> now")
    for (before, now), count in sorted(Counter((r["recorded"], r["now"]) for r in rows).items(), key=str):
        print(f"  {str(before):8} -> {now:16} {count}")

    changed = [r for r in rows if r["recorded"] != r["now"]]
    print(f"\nSteps whose outcome changed: {len(changed)}")
    for r in changed:
        print(f"  {r['task_id']} step {r['step']} {r['tool']}: {r['recorded']} ({r['recorded_method']}) -> {r['now']} ({r['now_method']})")
        print(f"      {r['reason'][:150]}")

    print(f"\nData changes rolled back: {sum(r['rolled_back'] for r in rows)}")
    for r in rows:
        if r["rolled_back"]:
            print(f"  {r['task_id']} step {r['step']} {r['tool']}: {r['reason'][:120]}")
    differing = [r for r in rows if r["result_differs"]]
    print(f"Results that differ from the recorded ones: {len(differing)}")
    for r in differing:
        print(f"  {r['task_id']} step {r['step']} {r['tool']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
