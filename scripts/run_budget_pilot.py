"""Fixed 12-task reviewer pilot with a conservative DeepSeek spend guard."""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from agent.llm import DeepSeekLLM
from evaluation.runner import load_experiment_config, run_experiment
from evaluation.tasks import load_tasks
from scripts.run_eval import write_summary

IDS = "U03 U06 D01 U09 U11 U13 U16 U17 U20 U26 D03 U28".split()


class BudgetDeepSeek(DeepSeekLLM):
    ceiling_cny = 3.0
    output_limit = 8192

    def __init__(self, ledger: Path):
        super().__init__()
        self._client = self._client.with_options(timeout=90, max_retries=0)
        self.spent_cny = 0.0
        self.stopped = False
        self.ledger = ledger

    def complete(self, system: str, user: str) -> str:
        input_bound = len(system.encode("utf-8")) + len(user.encode("utf-8")) + 256
        reservation = (input_bound * 2 + self.output_limit * 8) / 1_000_000
        if self.stopped or self.spent_cny + reservation > self.ceiling_cny:
            self.stopped = True
            raise RuntimeError("DeepSeek budget guard stopped further requests")
        started = time.perf_counter()
        try:
            if os.environ.get("DEEPSEEK_TRANSPORT") == "curl":
                r = self._curl_completion(system, user)
            else:
                r = self._client.chat.completions.create(
                model=self.model, temperature=self.temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=self.output_limit,
            )
        except Exception as exc:
            self.stopped = True
            raise RuntimeError(f"DeepSeek request stopped: {type(exc).__name__}") from None
        if r.usage is None:
            self.stopped = True
            raise RuntimeError("Missing provider usage; cannot safely continue budgeting")
        inp, out = r.usage.prompt_tokens, r.usage.completion_tokens
        self.usage.record((time.perf_counter() - started) * 1000, inp, out)
        self.spent_cny += (inp * 2 + out * 8) / 1_000_000
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"call": self.usage.calls, "input": inp, "output": out,
                                "conservative_cny": self.spent_cny,
                                "finish_reason": r.choices[0].finish_reason}) + "\n")
        if r.choices[0].finish_reason == "length":
            self.stopped = True
            raise RuntimeError("Output truncated at the pilot limit; stopped rather than silently score it")
        return r.choices[0].message.content or ""

    def _curl_completion(self, system, user):
        import subprocess
        from openai.types.chat import ChatCompletion
        base = str(self._client.base_url).rstrip("/")
        if not base.startswith("https://"):
            raise ValueError("HTTPS required")
        payload = json.dumps({"model": self.model, "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.output_limit})
        config = "\n".join(["url = " + json.dumps(base + "/chat/completions"),
            "header = " + json.dumps("Authorization: Bearer " + self._client.api_key),
            'header = "Content-Type: application/json"', "data = " + json.dumps(payload)]) + "\n"
        response = subprocess.run(["curl.exe", "--http1.1", "--silent", "--show-error",
            "--connect-timeout", "15", "--max-time", "120", "--write-out", "\n%{http_code}",
            "--config", "-"], input=config, text=True, encoding="utf-8", capture_output=True, timeout=125)
        if response.returncode:
            raise RuntimeError(f"curl transport exit {response.returncode}")
        body, _, status = response.stdout.rpartition("\n")
        if status != "200":
            raise RuntimeError(f"HTTP {status}; response omitted")
        return ChatCompletion.model_validate_json(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remaining", action="store_true", help="remaining 28 tasks after the fixed 12")
    parser.add_argument("--resume", action="store_true", help="keep completed runs, including failures")
    parser.add_argument("--ceiling", type=float, default=3.0, help="cumulative conservative CNY ceiling")
    args = parser.parse_args()
    if not 0 < args.ceiling <= 12:
        parser.error("ceiling must be positive and at most CNY12")
    load_dotenv(ROOT / ".env")
    if os.environ.get("LLM_PROVIDER") != "deepseek":
        raise RuntimeError("This pilot explicitly requires the DeepSeek analyst")
    name = "qwen_budget_remaining_b_20261114" if args.remaining else "qwen_budget_b_20261114"
    prior = ROOT / "outputs/eval/qwen_budget_b_20261114/status.json"
    prior_spend = 0.0
    if args.remaining and not args.resume:
        if prior.exists():
            status = json.loads(prior.read_text(encoding="utf-8"))
            if status["completed"] != 24 or status["stop_reason"]:
                raise RuntimeError("First phase stopped; diagnose before extending")
            prior_spend = status["deepseek_conservative_cny"]
        else:
            # Independent allocations allow two processes without racing on a
            # shared ledger: phase1<=3 and concurrent phase2<=9 => total<=12.
            runtime = json.loads(prior.with_name("runtime.json").read_text(encoding="utf-8"))
            if args.ceiling > 9 or runtime["deepseek_cny_ceiling"] > 3:
                raise RuntimeError("Concurrent extension requires allocations <=3 + <=9 CNY")
    out = ROOT / "outputs/eval" / name
    if args.resume:
        previous_status = json.loads((out / "status.json").read_text(encoding="utf-8"))
        previous_summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        prior_spend = previous_status["deepseek_conservative_cny"]
        shutil.copy2(out / "records.jsonl", out / "records_before_resume.jsonl")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ["RUNS_DIR"] = str(out / "runs")
    config_path = ROOT / "configs/experiment_qwen_reviewer.json"
    config = load_experiment_config(config_path)
    config.repeats = 1
    shutil.copy2(config_path, out / "config.json")
    tasks = {t.task_id: t for t in load_tasks(ROOT / config.tasks_path)}
    selected = [t for i, t in tasks.items() if i not in IDS] if args.remaining else [tasks[i] for i in IDS]
    planned = len(selected) * len(config.systems)
    manifest = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                ["agent/llm.py", "agent/core.py", "evaluation/runner.py", "scripts/run_eval.py",
                 "scripts/run_budget_pilot.py", "configs/experiment_qwen_reviewer.json", "data/benchmark_tasks.json"]}
    (out / ("resume_manifest.json" if args.resume else "manifest.json")).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    runtime_path = out / ("resume_runtime.json" if args.resume else "runtime.json")
    runtime_path.write_text(json.dumps({"ids": [t.task_id for t in selected], "repeats": 1, "max_tokens": 8192,
        "deepseek_cny_ceiling": args.ceiling, "prior_conservative_cny": prior_spend, "analyst": os.environ.get("DEEPSEEK_MODEL"),
        "reviewer": os.environ.get("GEMINI_MODEL"), "transport": os.environ.get("REVIEWER_TRANSPORT")}, indent=2), encoding="utf-8")
    llm = BudgetDeepSeek(out / "budget.jsonl")
    llm.ceiling_cny = args.ceiling
    llm.spent_cny = prior_spend
    if args.resume:
        for key in ["calls", "prompt_tokens", "completion_tokens", "latency_ms"]:
            setattr(llm.usage, key, previous_summary["llm_usage_total"].get(key, 0)
                    - previous_summary.get("independent_reviewer_usage", {}).get(key, 0))
    shutil.copy2(__file__, out / ("runner_snapshot_resume.py" if args.resume else "runner_snapshot.py"))

    def progress(r):
        last = r.attempts[-1] if r.attempts else {}
        print(r.task_id, r.system, "correct=", last.get("correct"),
              "DeepSeek conservative CNY=", round(llm.spent_cny, 4), flush=True)
        if llm.stopped or r.error:
            raise RuntimeError("Stopped on budget/request/truncation failure; completed records preserved")

    error = None
    try:
        run_experiment(selected, config, llm, records_path=out / "records.jsonl", on_record=progress, resume=args.resume)
    except Exception as exc:
        error = str(exc)
        print("PILOT STOP:", error, flush=True)
    from evaluation.metrics import RunRecord
    records = [RunRecord(**json.loads(x)) for x in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.resume:
        prefix = (out / "records_before_resume.jsonl").read_bytes()
        assert (out / "records.jsonl").read_bytes().startswith(prefix), "resume changed existing records"
    write_summary(out, records, llm.usage.to_dict())
    (out / "status.json").write_text(json.dumps({"completed": len(records), "planned": planned,
        "stop_reason": error, "deepseek_conservative_cny": llm.spent_cny}, indent=2), encoding="utf-8")
    backup = ROOT / "backup/eval" / name
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out, backup, dirs_exist_ok=args.resume)
    print("Saved and backed up", len(records), "of", planned, "runs", flush=True)


if __name__ == "__main__":
    main()
