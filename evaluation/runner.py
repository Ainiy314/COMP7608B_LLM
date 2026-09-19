"""Benchmark execution: run every configured system on every task.

Experimental configuration lives in ``configs/experiment.json`` (not in
code), so which systems are compared -- baselines, the 2x2 ablation, the
revision-off ablation -- is a data change. Each system run gets a fresh
``Agent`` (the fixed-sequence selector is stateful) and its full trajectory
is stored in the run record for reproducibility (CLAUDE.md section 16).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import LLMInterface
from baselines.no_tools import NoToolsBaseline
from evaluation.metrics import RunRecord
from evaluation.scoring import score_answer
from evaluation.tasks import EvalTask
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "experiment.json"


class ExperimentConfigError(ValueError):
    """The experiment configuration is incomplete or invalid (often: an
    experimental-design decision that has not been made yet)."""


@dataclass
class SystemSpec:
    name: str
    kind: str = "agent"
    """``"agent"`` (an ``Agent`` configuration) or ``"no_tools"`` (Baseline 1)."""
    agent_config: dict[str, Any] = field(default_factory=dict)
    """Overrides applied on top of the experiment-wide agent defaults."""


@dataclass
class ExperimentConfig:
    systems: list[SystemSpec]
    seed: int = 0
    repeats: int = 1
    tasks_path: str = "data/tasks.json"
    max_steps: int = 8
    max_revisions: int = 2
    fixed_tool_sequence: list[str] | None = None
    fixed_fill_arguments_with_llm: bool = True
    no_tools_max_rows: int = 20


_AGENT_FIELDS = {f.name for f in fields(AgentConfig)}


def load_experiment_config(path: str | Path = DEFAULT_CONFIG_PATH) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}  # "_decisions" etc. are notes
    systems = [_parse_system(entry) for entry in raw.pop("systems", [])]
    if not systems:
        raise ExperimentConfigError("experiment config defines no systems")
    names = [s.name for s in systems]
    if len(set(names)) != len(names):
        raise ExperimentConfigError(f"duplicate system names: {names}")

    known = {f.name for f in fields(ExperimentConfig)} - {"systems"}
    unknown = set(raw) - known
    if unknown:
        raise ExperimentConfigError(f"unknown experiment config keys: {sorted(unknown)}")
    config = ExperimentConfig(systems=systems, **raw)
    if config.repeats < 1:
        raise ExperimentConfigError("repeats must be >= 1")
    return config


def _parse_system(entry: dict[str, Any]) -> SystemSpec:
    entry = {k: v for k, v in entry.items() if not k.startswith("_")}
    name = entry.pop("name", None)
    kind = entry.pop("kind", "agent")
    if not name:
        raise ExperimentConfigError("every system needs a 'name'")
    if kind not in ("agent", "no_tools"):
        raise ExperimentConfigError(f"{name}: kind must be 'agent' or 'no_tools', got {kind!r}")
    unknown = set(entry) - _AGENT_FIELDS
    if unknown:
        raise ExperimentConfigError(f"{name}: unknown AgentConfig fields {sorted(unknown)}")
    return SystemSpec(name=name, kind=kind, agent_config=entry)


def build_system(spec: SystemSpec, config: ExperimentConfig, llm: LLMInterface) -> Any:
    """A fresh runnable system (object with ``run(task, dataframe)``)."""
    if spec.kind == "no_tools":
        return NoToolsBaseline(llm, max_rows=config.no_tools_max_rows)

    settings: dict[str, Any] = {
        "max_steps": config.max_steps,
        "max_revisions": config.max_revisions,
        "fixed_fill_arguments_with_llm": config.fixed_fill_arguments_with_llm,
        **spec.agent_config,
    }
    if settings.get("tool_selection_mode") == "fixed":
        if not config.fixed_tool_sequence:
            raise ExperimentConfigError(
                f"system {spec.name!r} uses fixed tool selection but 'fixed_tool_sequence' is not set "
                "in the experiment config (experimental-design decision D1, see DECISIONS.md)"
            )
        settings["fixed_tool_sequence"] = list(config.fixed_tool_sequence)
    return Agent(llm=llm, tools=ToolRegistry(), config=AgentConfig(**settings))


def run_one(
    spec: SystemSpec,
    config: ExperimentConfig,
    llm: LLMInterface,
    task: EvalTask,
    dataframe: pd.DataFrame,
    repeat: int = 0,
) -> RunRecord:
    system = build_system(spec, config, llm)  # config errors propagate: fail fast, don't record as a crash
    seed = config.seed + repeat
    random.seed(seed)
    np.random.seed(seed)

    record = RunRecord(
        task_id=task.task_id,
        category=task.category,
        system=spec.name,
        repeat=repeat,
        seed=seed,
        valid_tools=list(task.valid_tools),
    )
    try:
        state = system.run(task.question, dataframe.copy())
    except Exception as exc:  # noqa: BLE001 - a crashed run is recorded, not hidden
        record.error = f"{type(exc).__name__}: {exc}"
        return record

    for attempt in state.answer_attempts:
        score = score_answer(task.ground_truth, attempt.answer)
        record.attempts.append(
            {
                "answer": attempt.answer,
                "verified": attempt.verified,
                "accepted": attempt.accepted,
                "correct": score.correct,
                "accuracy": score.accuracy,
                "score_detail": score.detail,
            }
        )
    record.selected_tools = [s.selected_tool for s in state.tool_selections if s.selected_tool != "(none)"]
    record.cost = state.cost()
    record.trajectory = state.to_log_dict()
    return record


def run_experiment(
    tasks: list[EvalTask],
    config: ExperimentConfig,
    llm: LLMInterface,
    system_names: list[str] | None = None,
    records_path: str | Path | None = None,
    on_record: Callable[[RunRecord], None] | None = None,
) -> list[RunRecord]:
    """Run ``systems x tasks x repeats``. Records are appended to
    ``records_path`` (JSON lines) as they finish, so an interrupted
    experiment keeps its completed runs."""
    specs = [s for s in config.systems if system_names is None or s.name in system_names]
    if system_names is not None and len(specs) != len(set(system_names)):
        raise ExperimentConfigError(f"unknown systems requested: {sorted(set(system_names) - {s.name for s in specs})}")
    for spec in specs:  # validate every system before spending any LLM budget
        build_system(spec, config, llm)

    frames: dict[str, pd.DataFrame] = {}
    out = Path(records_path) if records_path else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)

    records: list[RunRecord] = []
    for task in tasks:
        if task.dataset not in frames:
            frames[task.dataset] = pd.read_csv(task.dataset_path())
        for spec in specs:
            for repeat in range(config.repeats):
                record = run_one(spec, config, llm, task, frames[task.dataset], repeat)
                records.append(record)
                if out:
                    with out.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record.to_dict(), default=str) + "\n")
                if on_record:
                    on_record(record)
    return records
