"""Iteration metrics: how did the agent's answer evolve, and did verification
change it? Offline, no model calls. (REQUIREMENT_AUDIT.md section 3.6.)

    python scripts/iteration_metrics.py outputs/eval/<run>/records.jsonl [more records.jsonl ...]

Per system:

1. **First vs final answer.** The first answer the agent submitted (held,
   rejected or accepted) against the final one: right->right, wrong->right,
   right->wrong, wrong->wrong. wrong->right is self-correction; right->wrong is
   the harm iteration can do.
2. **Verification use** (round 4): runs that used the ``verification`` tool,
   calls per mode, and how often a sensitivity run found that the result
   depends on the treatment.
3. **Candidate choice:** when a sensitivity run produced two different results
   for a step, both are scored against the ground truth; did the final answer
   pick the right one?
4. **Pre-answer review:** runs held once, and first vs final answer in them.
5. **Reliability flag:** the share of wrong answers flagged for review
   (detection) and of right answers flagged (false alarm), and accuracy with
   and without a flag.

Rounds 1-3 records have no verification tool, review or flag; those parts
then print nothing.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.scoring import score_answer  # noqa: E402
from evaluation.tasks import load_tasks  # noqa: E402


def correct(record: dict) -> bool:
    return bool(record["attempts"]) and record["attempts"][-1].get("correct") is True


def _score(truth, value) -> bool | None:
    """Score a candidate result as if it were the answer. A dict or list is
    scored as its text, so it counts as right when any number or label in it
    matches; callers treat two candidates that score the same as undecidable."""
    if value is None:
        return None
    text = json.dumps(value, default=str) if isinstance(value, (dict, list)) else str(value)
    return score_answer(truth, f"FINAL_ANSWER: {text}").correct


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="+")
    parser.add_argument("--tasks", default=str(REPO_ROOT / "data" / "benchmark_tasks.json"))
    args = parser.parse_args()
    truths = {t.task_id: t.ground_truth for t in load_tasks(args.tasks, check_datasets=False)}
    records = [json.loads(line) for path in args.records for line in open(path, encoding="utf-8")]
    systems = list(dict.fromkeys(r["system"] for r in records))

    for system in systems:
        runs = [r for r in records if r["system"] == system and r["attempts"]]
        print(f"\n===== {system}  ({len(runs)} runs, {sum(map(correct, runs))} correct)")

        flips = collections.Counter()
        for r in runs:
            first = r["attempts"][0].get("correct") is True
            flips[("right" if first else "wrong") + "->" + ("right" if correct(r) else "wrong")] += 1
        print("  first -> final answer:", dict(sorted(flips.items())))

        modes = collections.Counter()
        used = changed = 0
        choice = collections.Counter()
        for r in runs:
            steps = [o for o in r["trajectory"].get("observations", []) if o["tool_name"] == "verification"]
            if any((o["tool_input"] or {}).get("initiated_by") != "review" for o in steps):
                used += 1
            for o in steps:
                who = "system" if (o["tool_input"] or {}).get("initiated_by") == "review" else "agent"
                modes[(who, (o["tool_input"] or {}).get("mode"))] += 1
                data = o.get("data") or {}
                if o["status"] == "success" and data.get("mode") == "sensitivity" and data.get("changed"):
                    changed += 1
                    truth = truths.get(r["task_id"])
                    if truth is None:
                        continue
                    orig, alt = _score(truth, data.get("original")), _score(truth, data.get("alternative"))
                    if orig is None or alt is None or orig == alt:
                        continue
                    better = "alternative right" if alt else "original right"
                    choice[(better, "final right" if correct(r) else "final wrong")] += 1
        if modes:
            print(f"  verification: agent chose it in {used} runs; calls by (initiator, mode) {dict(modes)}; sensitivity showed a dependence {changed} times")
            print("  candidate choice (one candidate right):", dict(choice))

        held = [r for r in runs if r["trajectory"].get("answer_reviewed")]
        if held:
            after = collections.Counter(
                ("right" if r["attempts"][0].get("correct") is True else "wrong") + "->" + ("right" if correct(r) else "wrong")
                for r in held
            )
            print(f"  pre-answer review held {len(held)} runs; first -> final in them: {dict(sorted(after.items()))}")

        reviews = [r for r in runs if (r["trajectory"].get("candidate_review") or {}).get("status") == "ok"]
        if reviews:
            table = collections.Counter()
            for r in reviews:
                rv = r["trajectory"]["candidate_review"]
                truth = truths.get(r["task_id"])
                scores = {k: _score(truth, rv.get(k)) for k in ("original", "alternative")} if truth is not None else {}
                chosen = scores.get(rv["choice"]) if len(set(scores.values())) == 2 else None
                followed = rv.get("final_analyst_choice") == rv["choice"]
                table[(f"reviewer chose {rv['choice']}", "reviewer right" if chosen else ("reviewer wrong" if chosen is False else "unscorable"),
                       "analyst followed" if followed else "analyst did not follow", "final right" if correct(r) else "final wrong")] += 1
            print(f"  independent reviews: {len(reviews)}")
            for k, n in sorted(table.items()):
                print(f"    {k}: {n}")

        flagged = [r for r in runs if (r["trajectory"].get("reliability") or {}).get("for_review")]
        if any(r["trajectory"].get("reliability") for r in runs):
            wrong = [r for r in runs if not correct(r)]
            right = [r for r in runs if correct(r)]
            det = sum(1 for r in wrong if r in flagged)
            fa = sum(1 for r in right if r in flagged)
            unflagged = [r for r in runs if r not in flagged]
            flags = collections.Counter((r["trajectory"].get("reliability") or {}).get("flag") for r in runs)
            print(f"  reliability flags: {dict(flags)}")
            print(
                f"  flag for review: detection {det}/{len(wrong)}, false alarm {fa}/{len(right)}; "
                f"accuracy flagged {sum(map(correct, flagged))}/{len(flagged)}, "
                f"unflagged {sum(map(correct, unflagged))}/{len(unflagged)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
