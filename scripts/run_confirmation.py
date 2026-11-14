"""Frozen confirmation runner. --dry-run performs no model construction or calls."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from evaluation.runner import load_experiment_config, run_experiment
from evaluation.tasks import load_tasks
from evaluation.metrics import RunRecord
from scripts.run_budget_pilot import BudgetDeepSeek
from scripts.run_eval import write_summary

ROOT = Path(__file__).resolve().parent.parent


class ConfirmationBudget(BudgetDeepSeek):
    """Reserve ambiguous failed requests too; these are estimates, not bills."""
    def complete(self, system, user):
        before = self.spent_cny
        reservation = ((len(system.encode("utf-8")) + len(user.encode("utf-8")) + 256)*2
                       + self.output_limit*8)/1_000_000
        allowed = not self.stopped and before + reservation <= self.ceiling_cny
        try:
            return super().complete(system, user)
        except Exception:
            if allowed and self.spent_cny == before:
                self.spent_cny += reservation
                with self.ledger.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"input": 0, "output": 0,
                        "conservative_cny": self.spent_cny, "usage_unknown": True,
                        "reserved_cny": reservation, "finish_reason": "request_failed"}) + "\n")
            raise


def fingerprint(root=ROOT):
    paths = [root / "configs/experiment_confirmation_v1.json"]
    for directory in ("agent", "tools", "evaluation"):
        paths += sorted((root / directory).glob("*.py"))
    paths += [root / "scripts" / name for name in (
        "run_confirmation.py", "run_budget_pilot.py", "summarize_confirmation.py", "run_eval.py")]
    paths += sorted((root / "data/confirmation_v1").glob("*.csv"))
    paths += [root / "data/confirmation_v1/tasks.json"]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(out, ceiling, resume=False, config_path=None):
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("positive finite ceiling required")
    config_path = Path(config_path) if config_path else ROOT / "configs/experiment_confirmation_v1.json"
    config = load_experiment_config(config_path)
    tasks = load_tasks(ROOT / config.tasks_path)
    frozen = {"sha256": fingerprint(), "deepseek_ceiling_cny": ceiling,
              "transport": "curl", "output_limit": 8192}
    for path in [config_path, ROOT / config.tasks_path] + [t.dataset_path() for t in tasks]:
        frozen["sha256"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    if resume:
        if json.loads((out / "frozen.json").read_text(encoding="utf-8")) != frozen:
            raise ValueError("frozen code/config/data/budget changed; resume refused")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        shutil.copy2(config_path, out / "config.json")
        shutil.copy2(ROOT / config.tasks_path, out / "tasks.json")
        (out / "records.jsonl").touch()
    return config, tasks


def read_ledger(path):
    entries = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    usage = {"calls": len(entries), "prompt_tokens": sum(e["input"] for e in entries),
             "completion_tokens": sum(e["output"] for e in entries), "latency_ms": 0}
    return entries[-1]["conservative_cny"] if entries else 0.0, usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ceiling", type=float, required=True, help="DeepSeek estimate only; relay bill separate")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", default=str(ROOT / "configs/experiment_confirmation_v1.json"))
    args = parser.parse_args()
    if args.dry_run:
        config = load_experiment_config(args.config)
        tasks = load_tasks(ROOT / config.tasks_path)
        fingerprint()
        if not math.isfinite(args.ceiling) or args.ceiling <= 0:
            parser.error("positive finite ceiling required")
        print(json.dumps({"tasks": len(tasks), "systems": len(config.systems), "repeats": config.repeats,
                          "planned": len(tasks)*len(config.systems)*config.repeats, "network_calls": 0}))
        return
    out = Path(args.out).resolve()
    if not out.is_relative_to((ROOT / "outputs/eval").resolve()):
        parser.error("out must be within outputs/eval")
    config, tasks = prepare(out, args.ceiling, args.resume, args.config)
    prefix = (out / "records.jsonl").read_bytes()
    records = [RunRecord(**json.loads(s)) for s in prefix.decode("utf-8").splitlines()]
    identities = [(r.task_id, r.system, r.repeat) for r in records]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate recorded identities")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ["DEEPSEEK_TRANSPORT"] = "curl"
    os.environ["RUNS_DIR"] = str(out / "runs")
    llm = ConfirmationBudget(out / "budget.jsonl")
    llm.ceiling_cny = args.ceiling
    llm.spent_cny, prior_usage = read_ledger(llm.ledger)
    for key, value in prior_usage.items():
        setattr(llm.usage, key, value)
    # Freeze non-secret provider identities too, including endpoints; never keys.
    runtime = {"analyst_model": llm.model, "analyst_base": str(llm._client.base_url),
        "reviewer_model": os.environ.get("REVIEWER_MODEL") or os.environ.get("GEMINI_MODEL"),
        "reviewer_base": os.environ.get("REVIEWER_BASE_URL") or os.environ.get("GEMINI_BASE_URL"),
        "reviewer_transport": os.environ.get("REVIEWER_TRANSPORT", "sdk")}
    runtime["gemini_relay_model"] = os.environ.get("GEMINI_RELAY_MODEL")
    runtime["gemini_relay_base"] = os.environ.get("GEMINI_RELAY_BASE_URL")
    runtime["gemini_relay_transport"] = os.environ.get("GEMINI_RELAY_TRANSPORT")
    runtime_path = out / "runtime.json"
    if args.resume and runtime_path.exists() and json.loads(runtime_path.read_text(encoding="utf-8")) != runtime:
        raise ValueError("provider identity changed; resume refused")
    runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    stop = None
    def progress(record):
        records.append(record)
        print(record.task_id, record.system, record.repeat, "correct=", record.final and record.final.get("correct"), flush=True)
        if llm.stopped or record.error:
            raise RuntimeError("request/budget failure; failed identity retained")
    try:
        run_experiment(tasks, config, llm, records_path=out / "records.jsonl", on_record=progress, resume=True)
    except Exception as exc:
        stop = f"{type(exc).__name__}: run stopped; inspect retained records"
    finally:
        assert (out / "records.jsonl").read_bytes().startswith(prefix)
        _, usage = read_ledger(llm.ledger)
        write_summary(out, records, usage)
        (out / "status.json").write_text(json.dumps({"completed": len(records),
            "planned": len(tasks)*len(config.systems)*config.repeats, "stop_reason": stop,
            "deepseek_conservative_cny": llm.spent_cny, "relay_cost": "not estimated",
            "usage_latency": "not accumulated across resume"}, indent=2), encoding="utf-8")
        backup = ROOT / "backup/eval" / out.name
        if backup.resolve() == out:
            raise ValueError("invalid backup path")
        shutil.copytree(out, backup, dirs_exist_ok=True)
        print("Saved", len(records), "runs; stop:", stop, flush=True)


if __name__ == "__main__":
    main()
