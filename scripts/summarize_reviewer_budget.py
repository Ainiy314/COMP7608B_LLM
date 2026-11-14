"""Combine only the two disjoint budget phases and report paired outcomes."""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import RunRecord, _success_with_capabilities
from evaluation.uncertainty import paired_difference
from scripts.run_eval import write_summary


def main():
    phases = [ROOT / "outputs/eval" / n for n in
              ["qwen_budget_b_20261114", "qwen_budget_remaining_b_20261114"]]
    out = ROOT / "outputs/eval/qwen_budget_combined_b_20261114"
    out.mkdir(exist_ok=False)
    records, costs = [], []
    analyst_usage = {k: 0 for k in ["calls", "prompt_tokens", "completion_tokens", "latency_ms"]}
    for phase in phases:
        evidence = out / "phases" / phase.name
        evidence.mkdir(parents=True)
        for name in ["config.json", "manifest.json", "runtime.json", "status.json", "budget.jsonl",
                     "resume_manifest.json", "resume_runtime.json", "runner_snapshot.py", "runner_snapshot_resume.py"]:
            if (phase / name).exists():
                shutil.copy2(phase / name, evidence / name)
        rows = [RunRecord(**json.loads(x)) for x in (phase / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        records.extend(rows)
        status = json.loads((phase / "status.json").read_text(encoding="utf-8"))
        runtime = json.loads((phase / "runtime.json").read_text(encoding="utf-8"))
        summary = json.loads((phase / "summary.json").read_text(encoding="utf-8"))
        costs.append(status["deepseek_conservative_cny"] - runtime.get("prior_conservative_cny", 0))
        for key in analyst_usage:
            analyst_usage[key] += summary["llm_usage_total"].get(key, 0) - summary.get("independent_reviewer_usage", {}).get(key, 0)
    identities = [(r.task_id, r.system, r.repeat) for r in records]
    assert len(identities) == len(set(identities)), "overlapping runs"
    tasks = json.loads((ROOT / "data/benchmark_tasks.json").read_text(encoding="utf-8"))["tasks"]
    expected = {(t["task_id"], s, 0) for t in tasks for s in ["full_system_v5", "full_system_v6_qwen"]}
    complete = set(identities) == expected
    (out / "records.jsonl").write_text("".join(json.dumps(r.to_dict(), default=str)+"\n" for r in records), encoding="utf-8")
    summary = write_summary(out, records, analyst_usage)
    comparison = paired_difference(records, "full_system_v5", "full_system_v6_qwen", _success_with_capabilities)
    summary["budget_primary_comparison"] = comparison
    summary["complete_40_paired_tasks"] = complete
    summary["deepseek_conservative_cny"] = sum(costs)
    accounted = {key: sum((r.cost.get("llm") or {}).get(key, 0) for r in records) for key in analyst_usage}
    unassigned = {key: summary["llm_usage_total"].get(key, 0)-value for key,value in accounted.items()}
    summary["usage_not_attached_to_successful_state"] = unassigned
    # A raised/truncated run may never return an AnalysisState. Keep the
    # provider ledger totals rather than reporting its usage as zero.
    summary["failed_run_ids"] = [{"task_id": r.task_id, "system": r.system, "error": r.error}
                                 for r in records if r.error]
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    by = {(r.task_id, r.system): r for r in records}
    lines = ["# Budget-limited DeepSeek + Qwen evaluation", "",
             f"Complete 40-task paired coverage: {complete}; runs: {len(records)}.",
             "One repeat per task/arm; the previous exploratory pilot is excluded.", "",
             "| Task | Category | Control correct | Qwen correct |", "|---|---|---|---|"]
    for task in tasks:
        values = []
        for system in ["full_system_v5", "full_system_v6_qwen"]:
            r = by.get((task["task_id"], system))
            values.append(str(bool(r and r.final and r.final.get("correct"))))
        lines.append(f"| {task['task_id']} | {task['category']} | {' | '.join(values)} |")
    lines += ["", "Primary paired capability-aware difference:", "```json", json.dumps(comparison, indent=2), "```",
              "", f"Conservative DeepSeek cost estimate: CNY{sum(costs):.4f}; relay bill is separate.", "",
              "Known partial chart scoring and whole-answer fallbacks require separate audit; see audit files and the evaluation notes."]
    (out / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    ambiguous = []
    for r in records:
        if any(a.get("score_basis") == "whole_answer" for a in r.attempts):
            ambiguous.append({"task_id": r.task_id, "system": r.system, "attempts": r.attempts,
                              "review": r.trajectory.get("candidate_review")})
    (out / "whole_answer_audit.json").write_text(json.dumps(ambiguous, indent=2), encoding="utf-8")
    # Preserve the finite-evidence audit separately from the primary scores.
    import subprocess
    audited = subprocess.check_output([sys.executable, str(ROOT / "scripts/audit_chart_evidence.py"),
        *[str(p / "records.jsonl") for p in phases]], text=True, encoding="utf-8")
    json.loads(audited)
    (out / "chart_summary_audit.json").write_text(audited, encoding="utf-8")
    assets = []
    for r in records:
        for o in r.trajectory.get("observations", []):
            for artifact in o.get("artifacts", []):
                source = Path(artifact)
                if artifact.startswith("/artifacts/"):
                    source = ROOT / "outputs/plots" / Path(artifact).name
                if not source.resolve().is_relative_to(ROOT.resolve()):
                    continue
                if source.is_file():
                    dest = out / "plots" / source.name
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copy2(source, dest)
                    assets.append({"task_id": r.task_id, "system": r.system,
                                   "original": artifact, "saved": str(dest.relative_to(out))})
    (out / "artifact_manifest.json").write_text(json.dumps(assets, indent=2), encoding="utf-8")
    published = ROOT / "results/qwen-budget-b"
    published.mkdir(exist_ok=True)
    for name in ["results.md", "summary.json"]:
        shutil.copy2(out / name, published / name)
    backup = ROOT / "backup/eval/qwen_budget_combined_b_20261114"
    shutil.copytree(out, backup)
    print("Complete paired coverage:", complete, "runs:", len(records), "primary:", comparison)
    print("Conservative DeepSeek CNY:", sum(costs), "ambiguous runs:", len(ambiguous))
    for name, metrics in summary["by_system"].items():
        print(name, "success:", metrics["task_success_rate"], "efficiency:", metrics["efficiency"])


if __name__ == "__main__":
    main()
