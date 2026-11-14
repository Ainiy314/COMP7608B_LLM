"""Independent chart-summary audit; never modifies benchmark scores."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def box(values):
    x = np.asarray(values.dropna(), dtype=float)
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    inner = x[(x >= q1 - 1.5*(q3-q1)) & (x <= q3 + 1.5*(q3-q1))]
    return dict(n=len(x), q1=q1, median=med, q3=q3,
                whisker_low=inner.min(), whisker_high=inner.max(), n_outliers=len(x)-len(inner))


def reference(task):
    d = pd.read_csv(ROOT / task["dataset"], low_memory=False)
    tid = task["task_id"]
    if tid in {"U20", "U22", "U23", "U24", "U25", "U26"}:
        d = d.drop_duplicates().copy()
    if tid == "U20":
        d = d[d.cnt <= 10000]
        y = d.groupby("hr").cnt.mean().sort_index()
        return dict(n=len(y), y_first=y.iloc[0], y_last=y.iloc[-1], y_min=y.min(), y_max=y.max())
    if tid in {"U22", "U23"}:
        d["alcohol"] = pd.to_numeric(d.alcohol, errors="coerce")
        d = d[d.alcohol.between(0, 25)]
    if tid in {"U24", "U25"}:
        d["G3"] = pd.to_numeric(d.G3, errors="coerce")
        d = d[d.G3.between(0, 20)]
    if tid == "U24":
        d["studytime"] = pd.to_numeric(d.studytime, errors="coerce")
        d = d[d.studytime.between(1, 4)]
    if tid in {"U21", "U23", "U24"}:
        val, group = {"U21": ("cnt", "season"), "U23": ("alcohol", "wine_type"),
                      "U24": ("G3", "studytime")}[tid]
        return {"groups": {str(k): box(g[val]) for k, g in d.groupby(group)}}
    if tid in {"U22", "U25"}:
        x, y = ("alcohol", "quality") if tid == "U22" else ("absences", "G3")
        d = d[[x, y]].dropna()
        return dict(n=len(d), r=d[x].corr(d[y]))
    if tid == "U26":
        values = d.assign(rate=(d.y == "yes").astype(float)*100).groupby("job").rate.mean()
        return {"rates": values.to_dict()}
    if tid == "U27":
        x = d.age.dropna().to_numpy(dtype=float)
        counts, edges = np.histogram(x, bins=min(20, max(5, len(x)//5 or 1)))
        return dict(n=len(x), counts=counts.tolist(), bin_edges=edges.tolist())
    raise ValueError(tid)


def group_label(x):
    try:
        return str(float(x))
    except ValueError:
        return x


def differences(expected, actual, path=""):
    issues = []
    for k, v in expected.items():
        name = path + k
        if k not in actual:
            issues.append(name + ": missing")
        elif isinstance(v, dict):
            issues += differences(v, actual[k], name+".")
        elif isinstance(v, list):
            if not isinstance(actual[k], list) or len(v) != len(actual[k]) or not np.allclose(v, actual[k], atol=0.011, rtol=0):
                issues.append(name + ": values differ")
        else:
            tol = 0 if k in {"n", "n_outliers"} else 0.011
            if not isinstance(actual[k], (int, float)) or abs(float(v)-actual[k]) > tol:
                issues.append(f"{name}: expected {v}, observed {actual[k]}")
    return issues


def main():
    tasks = {t["task_id"]: t for t in json.loads((ROOT/"data/benchmark_tasks.json").read_text(encoding="utf-8"))["tasks"]}
    reports = []
    for file in sys.argv[1:]:
        for line in Path(file).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            t = tasks[r["task_id"]]
            if t["category"] != "visualization":
                continue
            expected = reference(t)
            checks = []
            for o in r["trajectory"].get("observations", []):
                if o.get("tool_name") != "visualization" or o.get("status") != "success":
                    continue
                data = dict(o.get("data") or {})
                if "groups" in expected:
                    exp = {"groups": {group_label(k): v for k,v in expected["groups"].items()}}
                    data["groups"] = {group_label(k): v for k,v in data.get("groups", {}).items()}
                elif "rates" in expected:
                    exp = expected
                    data["rates"] = dict(zip(data.get("categories", []), data.get("values", [])))
                else:
                    exp = expected
                issues = differences(exp, data)
                checks.append(dict(step=o["step"], args=o["tool_input"], issues=issues, artifacts=o.get("artifacts", [])))
            reports.append(dict(task_id=r["task_id"], system=r["system"], checks=checks,
                summary_matches=any(not c["issues"] for c in checks),
                limitation="Summary agreement is partial evidence, not proof of every point or image quality; up to0.011 numeric rounding allowed."))
    print(json.dumps(reports, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


if __name__ == "__main__":
    main()
