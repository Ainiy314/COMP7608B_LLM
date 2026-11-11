"""Re-score a finished experiment against the current task file, without new LLM calls.

    python scripts/rescore_eval.py outputs/eval/formal-v2/all                 # check only
    python scripts/rescore_eval.py outputs/eval/formal-v2/all --out outputs/eval/formal-v2/rescored

Every run's answers and tool steps are stored in ``records.jsonl``, so scoring
can be repeated. With the task file unchanged this is a reproducibility check:
every stored verdict must come out the same. After a reviewed correction of a
ground truth (an acceptable reading that was missing, a wrong value), it gives
the corrected scores; the report must then say what changed and why, and keep
the original numbers alongside. Changing scoring rules because a system would
look better is not a correction.

Without ``--out`` nothing is written: the script lists the changed verdicts.
With ``--out`` it writes re-scored records and a new summary there.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from agent.state import Observation  # noqa: E402
from evaluation.metrics import RunRecord  # noqa: E402
from evaluation.scoring import score_answer  # noqa: E402
from evaluation.tasks import load_tasks  # noqa: E402
from run_eval import write_summary  # noqa: E402
from tools.base import ToolStatus  # noqa: E402

_OBSERVATION_FIELDS = {"step", "tool_name", "tool_input", "summary", "data", "artifacts", "error"}


def _observations(record: dict) -> list[Observation]:
    result = []
    for raw in (record.get("trajectory") or {}).get("observations") or []:
        fields = {k: v for k, v in raw.items() if k in _OBSERVATION_FIELDS}
        result.append(Observation(status=ToolStatus(raw["status"]), **fields))
    return result


def rescore(records: list[dict], tasks: dict) -> list[tuple[str, str, int, int, object, object, str]]:
    """Re-score every attempt in place; return the changed verdicts."""
    changes = []
    for record in records:
        task = tasks[record["task_id"]]
        observations = _observations(record)
        for index, attempt in enumerate(record["attempts"]):
            score = score_answer(task.ground_truth, attempt["answer"], observations)
            if score.correct != attempt.get("correct"):
                changes.append((record["task_id"], record["system"], record["repeat"], index, attempt.get("correct"), score.correct, score.detail))
            attempt.update(correct=score.correct, accuracy=score.accuracy, score_detail=score.detail, score_basis=score.basis)
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--tasks", default=str(REPO_ROOT / "data" / "benchmark_tasks.json"))
    parser.add_argument("--out", help="write re-scored records and summary to this new directory")
    args = parser.parse_args()

    run = Path(args.run_dir)
    records = [json.loads(line) for line in (run / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = {t.task_id: t for t in load_tasks(args.tasks)}
    changes = rescore(records, tasks)

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{len(records)} runs, {sum(len(r['attempts']) for r in records)} answers re-scored; {len(changes)} verdicts changed")
    for task_id, system, repeat, index, old, new, detail in changes:
        print(f"  {task_id} {system}#{repeat} answer {index}: {old} -> {new} ({detail[:100]})")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True)
        (out / "records.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in records) + "\n", encoding="utf-8")
        for name in ("config.json", "parts.json"):
            if (run / name).is_file():
                shutil.copy(run / name, out / name)
        usage = json.loads((run / "summary.json").read_text(encoding="utf-8")).get("llm_usage_total") or {}
        write_summary(out, [RunRecord(**r) for r in records], usage)
        (out / "rescored_from.json").write_text(json.dumps({"source": str(run), "tasks": args.tasks, "changes": changes}, indent=2, default=str), encoding="utf-8")
        print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
