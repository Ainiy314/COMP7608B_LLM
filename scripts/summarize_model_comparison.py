"""Offline three-arm reviewer comparison; does not change scores."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from evaluation.metrics import RunRecord, _final_correct, _success_with_capabilities
from evaluation.uncertainty import task_ci, paired_difference


def main():
    root = Path(__file__).resolve().parent.parent
    out = root / "outputs/eval/gemini_comparison_b_20261114"
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    tasks = json.loads((out / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    systems = [s["name"] for s in config["systems"]]
    rows = [RunRecord(**json.loads(s)) for s in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    identities = [(r.task_id,r.system,r.repeat) for r in rows]
    expected = {(t["task_id"],s,i) for t in tasks for s in systems for i in range(config["repeats"])}
    assert len(identities) == len(set(identities)) and set(identities) <= expected
    stats = {}
    for s in systems:
        g = [r for r in rows if r.system == s]
        rv = [r.trajectory["candidate_review"] for r in g if r.trajectory.get("candidate_review")]
        stats[s] = {"n": len(g), "correct": sum(bool(_final_correct(r)) for r in g),
            "ordinary": task_ci(g, lambda r: float(bool(_final_correct(r)))), "primary": task_ci(g,_success_with_capabilities),
            "errors": [{"task":r.task_id,"error":r.error} for r in g if r.error],
            "chart_n": sum("chart" in r.required_capabilities for r in g),
            "chart_pass": sum("chart" in r.required_capabilities and bool(_success_with_capabilities(r)) for r in g),
            "wrong_to_right": sum(bool(r.first and not r.first.get("correct") and _final_correct(r)) for r in g),
            "right_to_wrong": sum(bool(r.first and r.first.get("correct") and not _final_correct(r)) for r in g),
            "review_triggered":len(rv), "abstained":sum(v.get("status") != "ok" for v in rv),
            "review_usage": {k:sum(v.get("usage",{}).get(k,0) for v in rv) for k in ("calls","prompt_tokens","completion_tokens")}}
    comparisons = {s:paired_difference(rows,systems[0],s,_success_with_capabilities) for s in systems[1:]}
    comparisons["gemini_minus_qwen"] = paired_difference(rows,systems[1],systems[2],_success_with_capabilities)
    result = {"complete":set(identities)==expected,"by_system":stats,"paired_differences":comparisons}
    (out / "model_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    def pct(x):return f"{100*x:.1f}%" if x is not None else "N/A"
    def ci(x):return f"[{pct(x['low'])},{pct(x['high'])}]"
    lines=["# 同批审查模型比较", "", f"完整覆盖：{result['complete']}；{len(rows)}/{len(expected)}次。", "",
           "| 指标 | DeepSeek对照 | DeepSeek＋Qwen一致性审查 | DeepSeek＋Gemini一致性审查 |", "|---|---:|---:|---:|"]
    fields=[("任务数/运行数",lambda v:str(v['n'])),("最终正确数",lambda v:str(v['correct'])),
        ("普通成功率",lambda v:pct(v['ordinary']['mean'])),("计入必需能力后的成功率（主指标）",lambda v:pct(v['primary']['mean'])),
        ("按题bootstrap95%区间",lambda v:ci(v['primary'])),("运行失败",lambda v:str(len(v['errors']))),
        ("图表题自动通过",lambda v:f"{v['chart_pass']}/{v['chart_n']}"),
        ("首答错→终答对",lambda v:str(v['wrong_to_right'])),("首答对→终答错",lambda v:str(v['right_to_wrong']))]
    lines += ["| "+label+" | "+" | ".join(fn(stats[s]) for s in systems)+" |" for label,fn in fields]
    for s,c in comparisons.items():
        lines += ["",f"{s}：差{100*c['mean']:+.1f}pp，95%区间[{100*c['low']:+.1f},{100*c['high']:+.1f}]pp。"]
    lines += ["", "开发重叠任务、单次重复，含服务及生成随机性；不证明上游模型身份，也不能将全部组间差归因审查。"]
    (out / "model_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    audit=subprocess.check_output([sys.executable,str(root/'scripts/audit_chart_evidence.py'),str(out/'records.jsonl')],text=True,encoding='utf-8')
    json.loads(audit)
    (out/'chart_summary_audit.json').write_text(audit,encoding='utf-8')
    dest=root/'results/gemini-comparison-b';dest.mkdir(parents=True,exist_ok=True)
    for name in ('model_comparison.md','model_comparison.json','chart_summary_audit.json'):
        shutil.copy2(out/name,dest/name)
    shutil.copytree(out,root/'backup/eval'/out.name,dirs_exist_ok=True)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
