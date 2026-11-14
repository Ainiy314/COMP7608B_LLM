"""Report the fixed full v5/v7 comparison without altering any scores."""
import json
from pathlib import Path
import shutil

from evaluation.metrics import RunRecord, _final_correct, _success_with_capabilities
from evaluation.uncertainty import task_ci, paired_difference


def main():
    root = Path(__file__).resolve().parent.parent
    out = root / "outputs/eval/consistent_full_b_20261114"
    rows = [RunRecord(**json.loads(line)) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    systems = ["full_system_v5", "full_system_v7_qwen_consistent"]
    expected = {(t["task_id"], s, 0) for t in json.loads((root / "data/benchmark_tasks.json").read_text(encoding="utf-8"))["tasks"] for s in systems}
    identities = [(r.task_id, r.system, r.repeat) for r in rows]
    assert len(identities) == len(set(identities)) and set(identities) == expected
    stats = {}
    for s in systems:
        group = [r for r in rows if r.system == s]
        reviews = [r.trajectory["candidate_review"] for r in group if r.trajectory.get("candidate_review")]
        stats[s] = {"n": len(group), "correct": sum(bool(_final_correct(r)) for r in group),
            "ordinary": task_ci(group, lambda r: float(bool(_final_correct(r)))),
            "primary": task_ci(group, _success_with_capabilities),
            "errors": [{"task": r.task_id, "error": r.error} for r in group if r.error],
            "chart_n": sum("chart" in r.required_capabilities for r in group),
            "chart_pass": sum("chart" in r.required_capabilities and bool(_success_with_capabilities(r)) for r in group),
            "wrong_to_right": sum(bool(r.first and not r.first.get("correct") and _final_correct(r)) for r in group),
            "right_to_wrong": sum(bool(r.first and r.first.get("correct") and not _final_correct(r)) for r in group),
            "review_triggered": len(reviews), "abstained": sum(r.get("status") != "ok" for r in reviews),
            "review_calls": sum(r.get("usage", {}).get("calls", 0) for r in reviews)}
    diff = paired_difference(rows, *systems, _success_with_capabilities)
    data = {"by_system": stats, "paired_primary_difference": diff}
    (out / "comparison.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    a,b = [stats[s] for s in systems]
    pct = lambda x: f"{100*x:.1f}%"
    ci = lambda x: f"[{pct(x['low'])},{pct(x['high'])}]"
    lines = ["# 调整审查机制后的40题结果", "", "| 指标 | DeepSeek对照 | DeepSeek＋Qwen一致性审查 |", "|---|---:|---:|"]
    entries = [("任务数/运行数",str(a['n']),str(b['n'])),("最终正确数",str(a['correct']),str(b['correct'])),
        ("普通成功率",pct(a['ordinary']['mean']),pct(b['ordinary']['mean'])),
        ("计入必需能力后的成功率（主指标）",pct(a['primary']['mean']),pct(b['primary']['mean'])),
        ("按题bootstrap95%区间",ci(a['primary']),ci(b['primary'])),
        ("运行失败",str(len(a['errors'])),str(len(b['errors']))),
        ("图表题自动通过",f"{a['chart_pass']}/{a['chart_n']}",f"{b['chart_pass']}/{b['chart_n']}"),
        ("错→对",str(a['wrong_to_right']),str(b['wrong_to_right'])),("对→错",str(a['right_to_wrong']),str(b['right_to_wrong']))]
    lines += [f"| {label} | {x} | {y} |" for label,x,y in entries]
    lines += ["", f"主指标配对差 {100*diff['mean']:+.1f}pp，95%区间[{100*diff['low']:+.1f},{100*diff['high']:+.1f}]pp。", "",
        "单次重复、开发任务重叠；失败保留分母。不能将独立首答随机性全部归因审查。图表为现有自动评分，并非完整视觉核查。"]
    (out / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    dest=root / "results/consistent-full-b"
    dest.mkdir(parents=True,exist_ok=True)
    for name in ("comparison.json","comparison.md"):
        shutil.copy2(out/name,dest/name)
    shutil.copytree(out,root / "backup/eval" / out.name,dirs_exist_ok=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
