"""Why the checks did not raise accuracy in formal-v2: the numbers behind
docs/evaluation/CHECKS_DIAGNOSIS.md. Offline, no model calls.

    python scripts/diagnose_checks.py outputs/eval/formal-v2/all/records.jsonl

Prints four tables:

1. tasks where B3, dynamic+checks (no revision) and B4 differ in successes;
2. answer-level right->wrong changes in B4 (an earlier rejected answer was
   right, the final one wrong);
3. B4 revisions by the check that triggered them, split by whether the run
   ended right or wrong;
4. B4 final answers by rule type, correctness and final check outcome;
5. an offline replay of A7 finding coverage (``agent/coverage.py``) on the
   final answers of the three dynamic systems: would it have raised an alarm?
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent.coverage import FindingCoverageCheck  # noqa: E402
from tools.base import ToolStatus  # noqa: E402

B3, CN, B4 = "dynamic_no_verification", "dynamic_verification_no_revision", "full_system"
DYNAMIC = (B3, CN, B4)


def correct(record: dict) -> bool:
    return bool(record["attempts"]) and record["attempts"][-1].get("correct") is True


def trigger_kind(text: str) -> str:
    t = text.lower()
    if "exact duplicate rows are removed" in t:
        return "S5 duplicate_sensitivity"
    if "disagreement" in t:
        return "S6 cross_check"
    if "answer_grounding" in t or "no step returned" in t:
        return "A2 answer_grounding"
    if "answer_provenance" in t or "source conflict" in t or "source step" in t:
        return "A3 answer_provenance"
    if "analysis contradicts" in t:
        return "A4 analysis_declaration"
    if "tool execution failed" in t or "error" in t:
        return "S1 execution_status"
    return "other"


def per_task(records: list[dict]) -> None:
    by = collections.defaultdict(list)
    for r in records:
        by[(r["system"], r["task_id"])].append(r)
    print("== 1. tasks where the dynamic systems differ (successes of 3)")
    totals = collections.Counter()
    for task in sorted({r["task_id"] for r in records}):
        s = [sum(correct(x) for x in by[(sy, task)]) for sy in DYNAMIC]
        if len(set(s)) > 1:
            rule = by[(B4, task)][0]["rule_type"]
            print(f"  {task:4} {rule:10} B3={s[0]} checks-no-revision={s[1]} B4={s[2]}")
        totals.update({sy: v for sy, v in zip(DYNAMIC, s)})
    print("  total successes:", dict(totals))


def right_to_wrong(records: list[dict]) -> None:
    flips = [
        (r["task_id"], r["repeat"])
        for r in records
        if r["system"] == B4 and any(a.get("correct") is True for a in r["attempts"][:-1]) and not correct(r)
    ]
    print(f"\n== 2. B4 answer-level right->wrong changes: {len(flips)} {flips}")


def revisions(records: list[dict]) -> None:
    kinds = collections.Counter()
    by_end = collections.Counter()
    for r in records:
        if r["system"] != B4:
            continue
        for v in r["trajectory"]["revisions"]:
            text = v["trigger_reason"]
            parts = re.split(r";\s*\[", text) if text.startswith("[") else [text]
            for part in parts:
                k = trigger_kind(part)
                kinds[k] += 1
                by_end[(k, correct(r))] += 1
    print("\n== 3. B4 revisions by trigger (a combined trigger counts once per named check)")
    for k, n in kinds.most_common():
        print(f"  {k:26} {n:3}   run ended right={by_end[(k, True)]:3} wrong={by_end[(k, False)]:3}")


def final_outcomes(records: list[dict]) -> None:
    table = collections.Counter()
    for r in records:
        if r["system"] == B4 and r["attempts"]:
            table[(r["rule_type"], "right" if correct(r) else "wrong", str(r["attempts"][-1].get("outcome")))] += 1
    print("\n== 4. B4 final answers: rule type, correctness, final check outcome")
    for key, n in sorted(table.items()):
        print(f"  {key[0]:10} {key[1]:5} {key[2]:16} {n}")


def replay_a7(records: list[dict]) -> None:
    check = FindingCoverageCheck()
    table = collections.Counter()
    for r in records:
        if r["system"] not in DYNAMIC or not r["attempts"]:
            continue
        tr = r["trajectory"]
        state = SimpleNamespace(
            findings=[SimpleNamespace(**f) for f in tr["findings"]],
            observations=[
                SimpleNamespace(
                    step=o["step"], tool_name=o["tool_name"], tool_input=o["tool_input"] or {}, status=ToolStatus(o["status"])
                )
                for o in tr["observations"]
            ],
            working_frame_changes=tr.get("working_frame_changes") or [],
        )
        final = tr["answer_attempts"][-1] if tr["answer_attempts"] else {}
        prov = final.get("provenance") or {}
        sources = prov.get("verified_source_steps") or prov.get("declared_source_steps") or []
        outcome = check.check(state, sources, None).outcome
        table[(r["system"], r["rule_type"], correct(r), outcome == "unstable")] += 1
    print("\n== 5. A7 replayed on final answers (no data_handling stated): alarms")
    for sy in DYNAMIC:
        for rule in ("explicit", "incomplete"):
            wrong = sum(v for (s, t, c, a), v in table.items() if s == sy and t == rule and not c)
            right = sum(v for (s, t, c, a), v in table.items() if s == sy and t == rule and c)
            aw = table[(sy, rule, False, True)]
            ar = table[(sy, rule, True, True)]
            print(f"  {sy:34} {rule:10} wrong {aw:2}/{wrong:<3} right {ar:2}/{right}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", help="records.jsonl of an evaluation run")
    args = parser.parse_args()
    records = [json.loads(line) for line in open(args.records, encoding="utf-8")]
    per_task(records)
    right_to_wrong(records)
    revisions(records)
    final_outcomes(records)
    replay_a7(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
