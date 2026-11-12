"""Request-handling logic for the API, kept out of the route functions.

Framework-agnostic (raises plain ``ValueError``, not ``HTTPException``) so
it's testable without spinning up FastAPI, and so ``main.py``'s routes
stay thin translators between HTTP and this module.

Systems are not defined here. The four baselines the UI offers (and every
other system) come from ``configs/experiment.json``, and are constructed by
``evaluation.runner.build_system`` -- the same function the experiment runner
uses. So a system means the same thing in a demo run and in an experiment.
"""

from __future__ import annotations

from pathlib import Path

import io
import os

import pandas as pd

from agent.llm import LLMInterface, build_llm_from_env
from evaluation import run_store
from evaluation.runner import ExperimentConfig, SystemSpec, build_system, load_experiment_config, with_overrides
from evaluation.tasks import EvalTask, TaskFormatError, load_tasks
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT, VisualizationTool

from backend.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DatasetSource,
    HealthResponse,
    SystemOut,
    SystemsResponse,
)

SAMPLE_CSV_PATH = REPO_ROOT / "data" / "sample.csv"
PLOTS_DIR = REPO_ROOT / "outputs" / "plots"

# The proposed adaptive agent (Baseline 4). Requests without a ``system`` get it,
# which is also the default ``AgentConfig`` behaviour the API had before systems existed.
# The system a request without ``system`` runs: the last one the UI lists (the proposed
# system in every config: full_system in formal-v2, full_system_v4_auto in round 4).


def get_health() -> HealthResponse:
    return HealthResponse(status="ok", llm_provider=os.environ.get("LLM_PROVIDER", "mock").lower())


def load_dataset(dataset: DatasetSource) -> pd.DataFrame:
    if dataset.kind == "sample":
        if not SAMPLE_CSV_PATH.exists():
            raise ValueError("bundled sample dataset is missing")
        return pd.read_csv(SAMPLE_CSV_PATH)

    if dataset.kind == "csv_text":
        if not dataset.csv_text or not dataset.csv_text.strip():
            raise ValueError("csv_text is required when dataset.kind == 'csv_text'")
        try:
            return pd.read_csv(io.StringIO(dataset.csv_text))
        except Exception as exc:  # noqa: BLE001 - surfaced to the client as a 400
            raise ValueError(f"could not parse csv_text as CSV: {exc}") from exc

    raise ValueError(f"unknown dataset kind {dataset.kind!r}")


def web_config_path() -> Path:
    """The experiment config the web UI offers systems from: the current
    design (round 4) unless ``EXPERIMENT_CONFIG`` names another file. The
    experiment runner's own default stays ``configs/experiment.json`` (formal-v2)."""
    import os

    return Path(os.environ.get("EXPERIMENT_CONFIG") or (REPO_ROOT / "configs" / "experiment_v5.json"))


def list_systems() -> SystemsResponse:
    """The systems the UI offers, in the order the experiment config lists them."""
    config = load_experiment_config(web_config_path())
    by_name = {s.name: s for s in config.systems}
    return SystemsResponse(
        systems=[_system_out(by_name[name]) for name in config.ui_systems],
        default=config.ui_systems[-1],
    )


def resolve_system(name: str, overrides: dict | None = None) -> tuple[ExperimentConfig, SystemSpec]:
    """Look a system up by name in the experiment config and apply request overrides."""
    config = load_experiment_config(web_config_path())
    matches = [s for s in config.systems if s.name == name]
    if not matches:
        raise ValueError(f"unknown system {name!r}; available: {[s.name for s in config.systems]}")
    return config, with_overrides(matches[0], overrides or {})


def _system_out(spec: SystemSpec) -> SystemOut:
    return SystemOut(name=spec.name, label=spec.label or spec.name, description=spec.description, kind=spec.kind)


def _build_tool_registry() -> ToolRegistry:
    from tools.data_inspection import DataInspectionTool
    from tools.python_analysis import PythonAnalysisTool
    from tools.sql_analysis import SQLAnalysisTool
    from tools.statistical_analysis import StatisticalAnalysisTool

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return ToolRegistry(
        [
            DataInspectionTool(),
            PythonAnalysisTool(),
            SQLAnalysisTool(),
            StatisticalAnalysisTool(),
            VisualizationTool(output_dir=str(PLOTS_DIR)),
        ]
    )


def _known_task(question: str, config: ExperimentConfig) -> EvalTask | None:
    """The evaluation task whose question is exactly ``question``, if there is one.
    A run of a known task is saved with its task id and scored against its ground
    truth. The dataset is not compared: that is the user's responsibility."""
    try:
        tasks = load_tasks(REPO_ROOT / config.tasks_path, check_datasets=False)
    except TaskFormatError:
        return None
    return next((t for t in tasks if t.question.strip() == question.strip()), None)


def list_runs() -> list[dict]:
    """Summaries of every saved run (UI and experiment), newest first."""
    return run_store.list_runs()


def get_run(run_id: str) -> dict:
    run = run_store.load_run(run_id)
    if run is None:
        raise ValueError(f"no saved run {run_id!r}")
    _mark_answer_check_blocking(run.get("response") or {})
    return run


def _mark_answer_check_blocking(response: dict) -> None:
    """Runs saved before ``blocking`` was recorded: look the system up in the
    configs to say whether its answer checks could reject. Unknown systems stay ``None``."""
    steps = [s for s in response.get("trajectory") or [] if (s.get("verification") or {}).get("scope") == "final"]
    if not steps or all("blocking" in s["verification"] for s in steps):
        return
    blocking = _system_blocks_on_answer_checks(response.get("system", ""))
    for step in steps:
        step["verification"].setdefault("blocking", blocking)


def _system_blocks_on_answer_checks(system: str) -> bool | None:
    for name in ("experiment_v5.json", "experiment_v4.json", "experiment_v3.json", "experiment.json"):
        try:
            config = load_experiment_config(REPO_ROOT / "configs" / name)
        except Exception:  # noqa: BLE001 - a missing or old config just means "not known"
            continue
        for spec in config.systems:
            if spec.name == system:
                return bool(spec.agent_config.get("answer_checks_blocking", True))
    return None


def run_analysis(request: AnalyzeRequest, llm: LLMInterface | None = None) -> AnalyzeResponse:
    if not request.task or not request.task.strip():
        raise ValueError("task must not be empty")

    name = request.system or load_experiment_config(web_config_path()).ui_systems[-1]
    overrides = request.config.model_dump() if request.config else None
    config, spec = resolve_system(name, overrides)

    df = load_dataset(request.dataset)
    system = build_system(spec, config, llm or build_llm_from_env(), tools=_build_tool_registry())

    state = system.run(request.task, df)
    response = AnalyzeResponse(**run_store.run_payload(state, spec.name, spec.label or spec.name))

    known = _known_task(request.task, config)
    summary = run_store.save_run(
        state,
        system=spec.name,
        system_label=spec.label,
        source="ui",
        task_id=known.task_id if known else None,
        ground_truth=known.ground_truth if known else None,
        payload=response.model_dump(mode="json"),
    )
    response.run_id = summary["run_id"]
    return response
