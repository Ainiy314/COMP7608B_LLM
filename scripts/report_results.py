"""Turn an experiment's summary.json into the report's result tables and figures.

    python scripts/report_results.py outputs/eval/formal-v2/all

Writes ``<run>/report/results.md`` (Markdown tables for chapter 7) and two
figures: ``success.png`` (success rate per system with 95% CI) and
``cost_vs_success.png``. Reads only ``summary.json`` and ``records.jsonl``;
nothing is recomputed differently from the metrics code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = [
    ("no_tools", "B1 no tools"),
    ("fixed_no_verification", "B2 fixed"),
    ("fixed_verification", "Fixed + checks"),
    ("dynamic_no_verification", "B3 dynamic"),
    ("dynamic_verification_no_revision", "Dynamic + checks, no revision"),
    ("full_system", "B4 full system"),
    # round 4
    ("fixed_verification_v4", "Fixed + verification tool"),
    ("full_system_v4_no_review", "B4 without review"),
    ("full_system_v4_auto", "B4 (round 4)"),
    # round 5
    ("full_system_v5", "B4 (round 5, fixed)"),
    ("dynamic_no_verification_noinstr", "B3, instruction removed (8 tasks)"),
    ("full_system_v5_noinstr", "B4 round 5, instruction removed (8 tasks)"),
]
CATEGORIES = ["data_exploration", "aggregation", "statistical_analysis", "visualization", "multi_step"]


def pct(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def ci(entry) -> str:
    if not entry or entry.get("mean") is None:
        return "–"
    return f"{100 * entry['mean']:.1f}% [{100 * entry['low']:.1f}, {100 * entry['high']:.1f}]"


def num(value, digits=0) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run = Path(args.run_dir)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    by_system = summary["by_system"]
    systems = [(key, label) for key, label in ORDER if key in by_system]
    out = run / "report"
    out.mkdir(exist_ok=True)
    md: list[str] = [f"# Results: `{run}`", ""]

    usage = summary.get("llm_usage_total") or {}
    md += [f"Runs: {sum(by_system[k]['n_runs'] for k, _ in systems)}; crashed: {sum(by_system[k]['n_crashed'] for k, _ in systems)}; "
           f"LLM calls: {num(usage.get('calls'))}; prompt tokens: {num(usage.get('prompt_tokens'))}; completion tokens: {num(usage.get('completion_tokens'))}", ""]

    md += ["## 7.1 Task quality (95% CI over tasks)", ""]
    md.append(table(
        ["System", "Success", "Success incl. capabilities", "Result accuracy", "Capability coverage"],
        [[label, ci(by_system[k]["confidence_intervals"]["task_success"]),
          ci(by_system[k]["confidence_intervals"]["task_success_with_capabilities"]),
          pct(by_system[k].get("result_accuracy")), pct((by_system[k].get("capabilities") or {}).get("rate"))] for k, label in systems]))

    md += ["", "## Pre-registered paired comparisons (treatment − baseline, 95% CI over tasks)", ""]
    rows = []
    for name, comp in summary.get("comparisons", {}).items():
        def diff(metric, scale=100.0, unit="pp"):
            entry = comp.get(metric) or {}
            if entry.get("mean") is None:
                return "–"
            mark = " *" if entry.get("excludes_zero") else ""
            return f"{scale * entry['mean']:+.1f}{unit} [{scale * entry['low']:+.1f}, {scale * entry['high']:+.1f}]{mark}"
        rows.append([name, f"{comp['baseline']} → {comp['treatment']}", diff("task_success"), diff("task_success_with_capabilities"),
                     diff("tokens", 1.0, ""), diff("latency_ms", 0.001, "s")])
    md.append(table(["Comparison", "Systems", "Δ success", "Δ success incl. capabilities", "Δ tokens", "Δ latency"], rows))
    md += ["", "`*` = the interval excludes zero.", ""]

    md += ["## 7.3 Checks and revision", ""]
    rows = []
    for k, label in systems:
        s = by_system[k]
        alarms = s.get("answer_alarms") or {}
        wrong, right = alarms.get("wrong_answers") or {}, alarms.get("right_answers") or {}
        steps = (s.get("step_check_outcomes") or {}).get("counts") or {}
        rec = s.get("recovery") or {}
        rows.append([label, pct((s.get("answer_outcomes") or {}).get("check_pass_rate")), pct(wrong.get("alarm_rate")),
                     pct(right.get("alarm_rate")), f"{rec.get('n_recovered', 0)}/{rec.get('n_first_attempt_wrong', 0)}",
                     ", ".join(f"{name} {count}" for name, count in steps.items() if count)])
    md.append(table(["System", "Answer check pass", "Alarm on wrong answers (detection)", "Alarm on right answers (false alarm)",
                     "Recovered / first wrong", "Step check outcomes"], rows))

    md += ["", "## 7.5 Robustness", ""]
    md.append(table(["System", "Success with data issues", "Success without", "Gap", "Repeat agreement"],
                    [[label, pct(by_system[k]["robustness"]["success_with_quality_issues"]), pct(by_system[k]["robustness"]["success_without_quality_issues"]),
                      pct(by_system[k]["robustness"]["gap"]), pct(by_system[k]["robustness"]["repeat_agreement"])] for k, label in systems]))

    md += ["", "## 7.6 Cost and latency (means per run)", ""]
    md.append(table(["System", "Steps", "Tool calls", "LLM calls", "Tokens", "Latency (s)", "Tokens per correct answer"],
                    [[label, num(e["mean_steps"], 1), num(e["mean_tool_calls"], 1), num(e["mean_llm_calls"], 1), num(e["mean_tokens"]),
                      num((e["mean_latency_ms"] or 0) / 1000, 1), num(e["tokens_per_correct_answer"])]
                     for k, label in systems for e in [by_system[k]["efficiency"]]]))

    md += ["", "## Success by category", ""]
    by_cat = summary.get("by_category", {})
    md.append(table(["System", *CATEGORIES], [[label, *[pct((by_cat.get(f"{k} / {c}") or {}).get("task_success_rate")) for c in CATEGORIES]] for k, label in systems]))
    md += ["", "## Success by rule type", ""]
    by_rule = summary.get("by_rule_type", {})
    md.append(table(["System", "explicit", "incomplete"], [[label, *[pct((by_rule.get(f"{k} / {t}") or {}).get("task_success_rate")) for t in ("explicit", "incomplete")]] for k, label in systems]))

    md += ["", "## After a setback (tool error / failed check): switched tool, and next step OK", ""]
    rows = []
    for k, label in systems:
        sa = by_system[k].get("strategy_adaptation") or {}
        cells = []
        for kind in ("tool_error", "check"):
            e = sa.get(kind) or {}
            cells.append(f"n={e.get('n_setbacks', 0)}, switch {pct(e.get('switch_rate'))}, ok after switch {pct(e.get('next_ok_after_switch'))}, ok after same {pct(e.get('next_ok_after_same_tool'))}")
        rows.append([label, *cells])
    md.append(table(["System", "Tool error", "Check"], rows))
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    labels = [label for _, label in systems]
    cis = [by_system[k]["confidence_intervals"]["task_success_with_capabilities"] for k, _ in systems]
    means = [100 * c["mean"] for c in cis]
    errors = [[100 * (c["mean"] - c["low"]) for c in cis], [100 * (c["high"] - c["mean"]) for c in cis]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(labels, means, xerr=errors, color="#4C72B0", capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel("Task success incl. required capabilities (%) with 95% CI")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(out / "success.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 4))
    for (k, label), mean in zip(systems, means):
        tokens = by_system[k]["efficiency"]["mean_tokens"]
        ax.scatter(tokens, mean, s=40)
        ax.annotate(label, (tokens, mean), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Mean tokens per run")
    ax.set_ylabel("Task success incl. capabilities (%)")
    fig.tight_layout()
    fig.savefig(out / "cost_vs_success.png", dpi=200)
    print(f"wrote {out / 'results.md'}, success.png, cost_vs_success.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
