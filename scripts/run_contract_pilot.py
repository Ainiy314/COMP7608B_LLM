"""Fixed 12-run development diagnostic; no failed-run retries."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import argparse

from dotenv import load_dotenv
from scripts.run_budget_pilot import BudgetDeepSeek
from scripts.run_eval import write_summary
from evaluation.runner import load_experiment_config, run_experiment
from evaluation.tasks import load_tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true", help="40-task v5/v7 paired evaluation")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")
    os.environ["LLM_PROVIDER"] = "deepseek"
    out = root / ("outputs/eval/consistent_full_b_20261114" if args.full else "outputs/eval/contract_review_b_20261114")
    out.mkdir(parents=True, exist_ok=args.resume)
    os.environ["RUNS_DIR"] = str(out / "runs")
    config_path = root / "configs/experiment_contract_review.json"
    config = load_experiment_config(config_path)
    if args.full:
        config.systems = config.systems[:2]
    tasks = {t.task_id: t for t in load_tasks(root / config.tasks_path)}
    selected = list(tasks.values()) if args.full else [tasks[t] for t in ("U13", "U14", "U28", "D09")]
    if not args.resume:
        raw = json.loads(config_path.read_text())
        if args.full:
            raw["systems"] = raw["systems"][:2]
        (out / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    paths = ["agent/core.py", "agent/reviewer.py", "tools/verification.py", "tools/data_contract.py",
             "scripts/run_contract_pilot.py", "data/benchmark_tasks.json"]
    (out / ("resume_manifest.json" if args.resume else "manifest.json")).write_text(json.dumps({p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths}, indent=2))
    llm = BudgetDeepSeek(out / "budget.jsonl")
    llm.ceiling_cny = 12.0 if args.full else 3.0
    from evaluation.metrics import RunRecord
    records = [RunRecord(**json.loads(line)) for line in (out / "records.jsonl").read_text().splitlines()] if args.resume else []
    prefix = (out / "records.jsonl").read_bytes() if args.resume else b""
    if args.resume:
        previous = json.loads((out / "status.json").read_text())
        llm.spent_cny = previous["deepseek_conservative_cny"]
    def progress(record):
        records.append(record)
        print(record.task_id, record.system, "correct=", record.attempts[-1].get("correct") if record.attempts else None,
              "conservative_DeepSeek_CNY=", round(llm.spent_cny, 4), flush=True)
        if llm.stopped or record.error:
            raise RuntimeError("Stopped on request/budget/truncation failure; records preserved")
    error = None
    try:
        run_experiment(selected, config, llm, records_path=out / "records.jsonl", on_record=progress, resume=args.resume)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(error, flush=True)
    finally:
        write_summary(out, records, llm.usage.to_dict())
        (out / "status.json").write_text(json.dumps({"completed": len(records), "planned": len(selected)*len(config.systems),
            "stop_reason": error, "deepseek_conservative_cny": llm.spent_cny,
            "deepseek_ceiling_cny": llm.ceiling_cny, "qwen_cost": "provider billing; unit not established"}, indent=2))
        backup = root / "backup/eval" / out.name
        assert (out / "records.jsonl").read_bytes().startswith(prefix)
        shutil.copytree(out, backup, dirs_exist_ok=args.resume)
        print("Saved and backed up", len(records), "runs", flush=True)


if __name__ == "__main__":
    main()
