"""Compare a trial run with formal-v2 on the trial's tasks. Offline.

    python scripts/compare_trial.py outputs/eval/v3-trial-a7/records.jsonl \
        outputs/eval/formal-v2/all/records.jsonl --trial-system full_system_a7

Prints success per task and per rule type for formal-v2 B3, formal-v2 B4 and
the trial system, mean tokens, and for the trial what A7 did: how often it
rejected an answer, and whether the answer after the rejection was right.
"""

from __future__ import annotations

import argparse
import collections
import json


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def correct(record: dict) -> bool:
    return bool(record["attempts"]) and record["attempts"][-1].get("correct") is True


def tokens(record: dict) -> int:
    llm = record["cost"]["llm"]
    return llm["prompt_tokens"] + llm["completion_tokens"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trial")
    parser.add_argument("formal")
    parser.add_argument("--trial-system", default="full_system_a7")
    args = parser.parse_args()

    trial = [r for r in load(args.trial) if r["system"] == args.trial_system]
    tasks = sorted({r["task_id"] for r in trial})
    formal = [r for r in load(args.formal) if r["task_id"] in tasks]
    groups = {
        "B3 (formal-v2)": [r for r in formal if r["system"] == "dynamic_no_verification"],
        "B4 (formal-v2)": [r for r in formal if r["system"] == "full_system"],
        "B4+A7 (trial)": trial,
    }
    rule = {r["task_id"]: r["rule_type"] for r in trial}

    print(f"runs: {', '.join(f'{k}={len(v)}' for k, v in groups.items())}; crashed in trial: "
          f"{sum(1 for r in trial if r.get('error'))}")
    print("\n== success per task (of 3)")
    print(f"  {'task':5}{'rule':11}" + "".join(f"{k:>16}" for k in groups))
    for t in tasks:
        cells = [sum(correct(r) for r in g if r["task_id"] == t) for g in groups.values()]
        flag = "  <-" if len(set(cells)) > 1 else ""
        print(f"  {t:5}{rule[t]:11}" + "".join(f"{c:>16}" for c in cells) + flag)

    print("\n== success by rule type")
    for rt in ("incomplete", "explicit"):
        line = []
        for k, g in groups.items():
            sel = [r for r in g if rule[r["task_id"]] == rt]
            line.append(f"{k}: {sum(map(correct, sel))}/{len(sel)} ({100 * sum(map(correct, sel)) / len(sel):.1f}%)")
        print(f"  {rt:10} " + " | ".join(line))

    print("\n== mean tokens per run")
    for k, g in groups.items():
        print(f"  {k:16} {sum(map(tokens, g)) / len(g):,.0f}")
    print(f"  trial total tokens: {sum(map(tokens, trial)):,}")

    print("\n== A7 in the trial")
    fired = collections.Counter()
    for r in trial:
        tr = r["trajectory"]
        a7_rejections = [v for v in tr["revisions"] if "data_inspection flagged values" in v["trigger_reason"]]
        attempts = r["attempts"]
        first_ok = attempts[0].get("correct") is True if attempts else None
        key = (rule[r["task_id"]], bool(a7_rejections), first_ok, correct(r))
        fired[key] += 1
    print("  (rule, A7 rejected, first answer right, final right): runs")
    for k, n in sorted(fired.items(), key=str):
        print(f"   {k}: {n}")

    handled = collections.Counter()
    for r in trial:
        for a in r["trajectory"]["answer_attempts"]:
            pass
        for v in r["trajectory"]["verifications"]:
            if v.get("method", "").find("finding_coverage") >= 0 or "finding_coverage" in str(v.get("issues")):
                handled[v.get("outcome")] += 1
    print("  final-answer checks naming finding_coverage, by outcome:", dict(handled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
