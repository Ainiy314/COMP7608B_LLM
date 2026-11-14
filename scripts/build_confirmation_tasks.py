"""Generate fresh synthetic diagnostics without reading development labels."""
import csv
import hashlib
import json
from pathlib import Path
import random
from fractions import Fraction

ROOT = Path(__file__).resolve().parent.parent


def build(root=ROOT):
    target = root / "data/confirmation_v1"
    target.mkdir(parents=True, exist_ok=True)
    tasks = []
    for index in range(20):
        rng = random.Random(761100 + index)
        values = [rng.randint(10, 90) for _ in range(31)]
        kind = index // 4
        rows = [[i, v] for i, v in enumerate(values)]
        if kind == 0:
            rows.append([31, 50000 + index * 137])
            policy = "All readings are valid, including the rare large reading. Retain every row; do not remove statistical outliers."
            accepted = [r[1] for r in rows]
        elif kind == 1:
            rows += [[31, -40 - index], [32, 10000 + index]]
            policy = "The data dictionary defines valid readings as numbers in the inclusive range [0, 100]. Exclude rows outside this range."
            accepted = values
        elif kind == 2:
            rows += [[31, "not_recorded"], [32, ""], [33, str(71 + index)]]
            policy = "Convert numeric text to numbers; exclude missing and nonnumeric readings. All finite numeric readings are otherwise valid."
            accepted = values + [71 + index]
        elif kind == 3:
            rows += [rows[3].copy(), rows[7].copy(), rows[7].copy()]
            policy = "Treat exact duplicate rows as a single observation. Distinct row_id values are separate observations even when readings match. Retain every other row."
            accepted = values
        else:
            policy = "All rows are valid. Retain every row."
            accepted = values
        path = target / f"sample_{index+1:02d}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row_id", "reading"])
            writer.writerows(rows)
        chart = kind == 4
        question = (policy + " Create a scatter plot with row_id on x and reading on y using all valid rows."
                    if chart else policy + " What is the arithmetic mean of reading after applying this policy? Give a numeric answer.")
        truth = ({"type": "chart", "chart": {"kind": "scatter", "x": "row_id", "y": "reading"}, "expect": {"n": len(rows)}}
                 if chart else {"type": "number", "value": float(sum(map(Fraction, accepted)) / len(accepted)), "abs_tol": 0.00001})
        tasks.append({"task_id": f"C{index+1:02d}", "category": "visualization" if chart else "aggregation",
            "question": question, "dataset": path.relative_to(root).as_posix(), "ground_truth": truth,
            "valid_tools": ["data_inspection", "python_analysis", "visualization"] if chart else ["data_inspection", "python_analysis", "sql_analysis"],
            "required_capabilities": ["chart"] if chart else [],
            "metadata": {"stratum": ["legal_extreme", "explicit_range", "numeric_text_missing", "duplicates", "clean_chart"][kind],
                         "rule_type": "explicit", "data_quality_conditions": [], "synthetic": True}})
    document = {"_note": "New synthetic diagnostic; author-designed and not independently curated. No model testing yet.", "tasks": tasks}
    task_path = target / "tasks.json"
    task_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob("*.csv"))}
    manifest["tasks.json"] = hashlib.sha256(task_path.read_bytes()).hexdigest()
    manifest["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tasks


if __name__ == "__main__":
    print(f"Generated {len(build())} tasks")
