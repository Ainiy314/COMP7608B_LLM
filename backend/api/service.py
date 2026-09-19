"""Request-handling logic for the API, kept out of the route functions.

Framework-agnostic (raises plain ``ValueError``, not ``HTTPException``) so
it's testable without spinning up FastAPI, and so ``main.py``'s routes
stay thin translators between HTTP and this module.
"""

from __future__ import annotations

import dataclasses
import io
import os
from pathlib import Path

import pandas as pd

from agent.core import Agent, AgentConfig
from agent.llm import LLMInterface, build_llm_from_env
from agent.trajectory import analysis_state_snapshot, build_trajectory, final_answer_summary
from tools.registry import ToolRegistry
from tools.visualization import REPO_ROOT, VisualizationTool

from backend.api.schemas import AnalyzeRequest, AnalyzeResponse, DatasetSource, HealthResponse

SAMPLE_CSV_PATH = REPO_ROOT / "data" / "sample.csv"
PLOTS_DIR = REPO_ROOT / "outputs" / "plots"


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


def build_agent(llm: LLMInterface | None = None, config_overrides: dict | None = None) -> Agent:
    llm = llm or build_llm_from_env()
    config = AgentConfig()
    if config_overrides:
        merged = {**dataclasses.asdict(config), **{k: v for k, v in config_overrides.items() if v is not None}}
        config = AgentConfig(**merged)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return Agent(llm=llm, tools=_build_tool_registry(), config=config)


def _build_tool_registry() -> ToolRegistry:
    from tools.data_inspection import DataInspectionTool
    from tools.python_analysis import PythonAnalysisTool
    from tools.statistical_analysis import StatisticalAnalysisTool

    return ToolRegistry(
        [
            DataInspectionTool(),
            PythonAnalysisTool(),
            StatisticalAnalysisTool(),
            VisualizationTool(output_dir=str(PLOTS_DIR)),
        ]
    )


def _artifact_url(local_path: str) -> str:
    return f"/artifacts/{Path(local_path).name}"


def run_analysis(request: AnalyzeRequest, llm: LLMInterface | None = None) -> AnalyzeResponse:
    if not request.task or not request.task.strip():
        raise ValueError("task must not be empty")

    df = load_dataset(request.dataset)
    config_overrides = request.config.model_dump() if request.config else None
    agent = build_agent(llm=llm, config_overrides=config_overrides)

    state = agent.run(request.task, df)
    log = state.to_log_dict()

    artifacts = [
        _artifact_url(path)
        for obs in log["observations"]
        for path in obs.get("artifacts", [])
    ]
    return AnalyzeResponse(
        **log,
        artifacts=artifacts,
        answer=final_answer_summary(state),
        trajectory=[step.to_dict() for step in build_trajectory(state, _artifact_url)],
        analysis_state=analysis_state_snapshot(state, _artifact_url),
    )
