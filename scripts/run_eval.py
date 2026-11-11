"""Run the experiment: every system in the experiment config on every task.

    python scripts/run_eval.py                       # all systems, tasks from the config
    python scripts/run_eval.py --systems full_system dynamic_no_verification
    python scripts/run_eval.py --limit 3             # first 3 tasks only (cheap smoke run)
    python scripts/run_eval.py --resume outputs/eval/<timestamp>   # finish an interrupted run

Writes ``outputs/eval/<timestamp>/`` with ``records.jsonl`` (one full run per
line, trajectory included), ``summary.json`` (metrics per system and per
category) and a copy of the config used. Needs a real LLM provider
(``LLM_PROVIDER=deepseek`` + ``DEEPSEEK_API_KEY``); the mock provider would
produce meaningless numbers, so it is refused unless ``--allow-mock``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

from agent.llm import build_llm_from_env  # noqa: E402
from evaluation.metrics import paired_comparisons, summarize_by  # noqa: E402
from evaluation.runner import DEFAULT_CONFIG_PATH, load_experiment_config, run_experiment  # noqa: E402
from evaluation.tasks import load_tasks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--tasks", help="task file (default: tasks_path from the config)")
    parser.add_argument("--systems", nargs="+", help="run only these systems")
    parser.add_argument("--limit", type=int, help="run only the first N tasks")
    parser.add_argument("--resume", help="continue the run in this directory; finished runs are not repeated")
    parser.add_argument("--allow-mock", action="store_true", help="allow LLM_PROVIDER=mock (pipeline smoke test only)")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    if os.environ.get("LLM_PROVIDER", "mock").lower() == "mock" and not args.allow_mock:
        print("LLM_PROVIDER is 'mock' (or unset): results would be meaningless. Set LLM_PROVIDER=deepseek in .env.")
        return 2

    config = load_experiment_config(args.config)
    tasks = load_tasks(REPO_ROOT / (args.tasks or config.tasks_path))
    if args.limit:
        tasks = tasks[: args.limit]

    if args.resume:
        out_dir = Path(args.resume)
        if not (out_dir / "records.jsonl").is_file():
            print(f"nothing to resume: no records.jsonl in {out_dir}")
            return 2
    else:
        out_dir = REPO_ROOT / "outputs" / "eval" / datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir.mkdir(parents=True)
        shutil.copy(args.config, out_dir / "config.json")

    llm = build_llm_from_env()
    print(f"{len(tasks)} tasks x {len(config.systems)} systems x {config.repeats} repeats -> {out_dir}")

    records = run_experiment(
        tasks,
        config,
        llm,
        system_names=args.systems,
        records_path=out_dir / "records.jsonl",
        resume=bool(args.resume),
        on_record=lambda r: print(f"  {r.task_id} {r.system}#{r.repeat}: " + (f"CRASHED {r.error}" if r.error else str((r.final or {}).get("correct")))),
    )

    summary = {
        "by_system": summarize_by(records),
        "by_category": summarize_by(records, key=lambda r: f"{r.system} / {r.category}"),
        "by_rule_type": summarize_by(records, key=lambda r: f"{r.system} / {r.rule_type}"),
        "comparisons": paired_comparisons(records),
        "llm_usage_total": llm.usage.to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary["by_system"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
