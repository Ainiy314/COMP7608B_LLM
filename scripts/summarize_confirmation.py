"""Offline task-clustered statistics and independent scatter-summary audit."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from evaluation.metrics import RunRecord, _final_correct, _success_with_capabilities
from evaluation.uncertainty import task_ci, paired_difference

ROOT = Path(__file__).resolve().parent.parent


def chart_audit(record, task):
    frame = pd.read_csv(ROOT / task["dataset"])
    expected = {"n": len(frame), "r": frame.row_id.corr(frame.reading)}
    checks = []
    for o in record.trajectory.get("observations", []):
        if o.get("tool_name") != "visualization" or o.get("status") != "success":
            continue
        data, args = o.get("data") or {}, o.get("tool_input") or {}
        issues = []
        if any(args.get(k) != v for k, v in {"kind": "scatter", "x": "row_id", "y": "reading"}.items()):
            issues.append("wrong chart or columns")
        for key, value in expected.items():
            actual = data.get(key)
            if not isinstance(actual, (int, float)) or not math.isfinite(actual) or abs(actual-value) > (0 if key == "n" else 0.011):
                issues.append("mismatch: " + key)
        checks.append({"step": o.get("step"), "issues": issues})
    return {"task_id": record.task_id, "system": record.system, "repeat": record.repeat,
            "checks": checks, "summary_matches": any(not c["issues"] for c in checks),
            "limitation": "Point count/correlation only; not every point or visual quality"}


def summarize(out):
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tasks = {t["task_id"]: t for t in json.loads((out / "tasks.json").read_text(encoding="utf-8"))["tasks"]}
    records = [RunRecord(**json.loads(s)) for s in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    systems = [s["name"] for s in config["systems"]]
    expected = {(t, s, i) for t in tasks for s in systems for i in range(config["repeats"])}
    identities = [(r.task_id, r.system, r.repeat) for r in records]
    if len(identities) != len(set(identities)) or not set(identities) <= expected:
        raise ValueError("duplicate or unexpected run identities")
    result = {"complete": set(identities) == expected, "completed": len(records), "planned": len(expected), "by_system": {}}
    for system in systems:
        group = [r for r in records if r.system == system]
        reviews = [r.trajectory["candidate_review"] for r in group if r.trajectory.get("candidate_review")]
        result["by_system"][system] = {"n_runs": len(group), "n_tasks": len({r.task_id for r in group}),
            "final_correct": sum(bool(_final_correct(r)) for r in group),
            "ordinary": task_ci(group, lambda r: float(bool(_final_correct(r)))),
            "primary": task_ci(group, _success_with_capabilities), "failures": sum(bool(r.error) for r in group),
            "wrong_to_right": sum(bool(r.first and not r.first.get("correct") and _final_correct(r)) for r in group),
            "right_to_wrong": sum(bool(r.first and r.first.get("correct") and not _final_correct(r)) for r in group),
            "review_triggered": len(reviews), "review_abstained": sum(v.get("status") != "ok" for v in reviews),
            "accepted_advice_accuracy": "not assessed; requires candidate evidence audit"}
    result["paired_differences"] = {s: paired_difference(records, systems[0], s, _success_with_capabilities) for s in systems[1:]}
    result["interpretation"] = "Provisional while incomplete; task-cluster bootstrap, not independent repeat resampling. Author-designed synthetic diagnostics."
    charts = [chart_audit(r, tasks[r.task_id]) for r in records if tasks[r.task_id]["category"] == "visualization"]
    (out / "confirmation_statistics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "confirmation_chart_audit.json").write_text(json.dumps(charts, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    print(json.dumps(summarize(parser.parse_args().out), indent=2))
