"""Combine experiment parts run in parallel into one result.

    python scripts/merge_eval.py outputs/eval/part1 outputs/eval/part2 --out outputs/eval/combined

Each part is a directory written by ``scripts/run_eval.py`` (one process per
group of systems). The parts' ``records.jsonl`` are concatenated into
``<out>/records.jsonl`` and the summary is recomputed over all of them, so the
paired comparisons between systems from different parts are included. A
``(task, system, repeat)`` that appears in two parts is an error: the parts
must not overlap. Token usage is the sum of the parts' totals.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluation.metrics import RunRecord  # noqa: E402
from run_eval import write_summary  # noqa: E402


def merge(parts: list[Path], out_dir: Path) -> dict:
    records, lines, seen, usage = [], [], set(), {}
    for part in parts:
        path = part / "records.jsonl"
        if not path.is_file():
            raise SystemExit(f"no records.jsonl in {part}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = RunRecord(**json.loads(line))
            key = (record.task_id, record.system, record.repeat)
            if key in seen:
                raise SystemExit(f"{key} appears in more than one part")
            seen.add(key)
            records.append(record)
            lines.append(line)
        summary_path = part / "summary.json"
        if summary_path.is_file():
            for name, value in (json.loads(summary_path.read_text(encoding="utf-8")).get("llm_usage_total") or {}).items():
                if isinstance(value, (int, float)):
                    usage[name] = usage.get(name, 0) + value

    out_dir.mkdir(parents=True)
    (out_dir / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (parts[0] / "config.json").is_file():
        shutil.copy(parts[0] / "config.json", out_dir / "config.json")
    (out_dir / "parts.json").write_text(json.dumps([str(p) for p in parts], indent=2), encoding="utf-8")
    return write_summary(out_dir, records, usage)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="+", help="directories written by run_eval.py")
    parser.add_argument("--out", required=True, help="new directory for the combined result")
    args = parser.parse_args()
    summary = merge([Path(p) for p in args.parts], Path(args.out))
    print(f"{len(summary['by_system'])} systems from {len(args.parts)} parts merged -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
