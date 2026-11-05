"""Generate the frontend's test fixtures from the *real* backend.

The Vue component tests need trajectory data. Rather than hand-writing JSON
that could drift from the API, each fixture here is the actual
``AnalyzeResponse`` produced by ``backend.api.service.run_analysis`` -- the
same code path as ``POST /api/analyze`` -- with a deterministic LLM double
standing in for DeepSeek. ``tests/test_trajectory_api.py`` checks that the
committed files still match the current schema and step structure.

    python -m tests.support.frontend_fixture      # rewrite frontend/src/__fixtures__/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.llm import MockLLM
from backend.api import service
from backend.api.schemas import AnalyzeRequest, DatasetSource
from evaluation.tasks import load_tasks
from tests.support.reactive_llm import ReactiveLLM
from tools.visualization import REPO_ROOT

FIXTURE_DIR = REPO_ROOT / "frontend" / "src" / "__fixtures__"


def _understanding(question: str) -> str:
    return json.dumps(
        {"objective": question, "expected_output": "a number", "candidate_operations": ["inspection", "aggregation"], "ambiguities": []}
    )


def _candidates(chosen: str, scores: dict[str, float]) -> list[dict[str, Any]]:
    return [
        {
            "tool": tool,
            "relevance": scores[tool],
            "expected_reliability": 0.9,
            "estimated_cost": 0.3,
            "rationale": "best fit now" if tool == chosen else "not needed at this point",
        }
        for tool in ("data_inspection", "python_analysis", "statistical_analysis", "visualization")
    ]


def _call(tool: str, arguments: dict, objective: str, reason: str, scores: dict[str, float], interpretation: str = "") -> str:
    return json.dumps(
        {
            "interpretation": interpretation,
            "next_objective": objective,
            "candidates": _candidates(tool, scores),
            "action": "call_tool",
            "selected_tool": tool,
            "arguments": arguments,
            "confidence": 0.85,
            "reason": reason,
        }
    )


def _answer(text: str, interpretation: str = "", source_steps: list[int] | None = None, analysis: dict | None = None) -> str:
    return json.dumps(
        {
            "interpretation": interpretation,
            "action": "final_answer",
            "final_answer": text,
            "source_steps": source_steps,
            "analysis": analysis,
            "reason": "the results contain what is needed",
        }
    )


def _sample_run(task: str, responses: list[str]) -> dict[str, Any]:
    request = AnalyzeRequest(task=task, dataset=DatasetSource(kind="sample"))
    return service.run_analysis(request, llm=MockLLM(responses)).model_dump(mode="json")


def build_fixtures() -> dict[str, dict[str, Any]]:
    """name -> API response, for three runs that together exercise every step
    status the UI has to render."""
    tasks = {t.task_id: t for t in load_tasks(REPO_ROOT / "data" / "tasks.json")}
    dirty_csv = (REPO_ROOT / "data" / "dirty_sales.csv").read_text(encoding="utf-8")

    # 1. A run with a failed tool, a failed verification, a revision, and recovery:
    #    inspection -> statistical_analysis (errors on text column) -> python (fails
    #    duplicate check) -> python (verified) -> final answer.
    t17 = tasks["T17"].question
    full = service.run_analysis(
        AnalyzeRequest(task=t17, dataset=DatasetSource(kind="csv_text", csv_text=dirty_csv)),
        llm=ReactiveLLM(careful=False),
    ).model_dump(mode="json")

    # 2. A run that draws a plot (artifact URL) and answers.
    plot = _sample_run(
        "Show the distribution of sales and say how many rows there are.",
        [
            _understanding("Show the distribution of sales and say how many rows there are."),
            _call("data_inspection", {"aspect": "overview"}, "see the columns and row count", "the data has not been looked at yet",
                  {"data_inspection": 0.95, "python_analysis": 0.4, "statistical_analysis": 0.1, "visualization": 0.3}),
            _call("visualization", {"kind": "histogram", "x": "sales"}, "plot the sales distribution",
                  "the task asks for a distribution, which a histogram shows", {"data_inspection": 0.1, "python_analysis": 0.3, "statistical_analysis": 0.1, "visualization": 0.95},
                  interpretation="12 rows; sales is numeric with one blank"),
            _answer("The dataset has 12 rows; the histogram of sales was saved.", interpretation="the histogram was created", source_steps=[1]),
        ],
    )

    # 3. A run whose first final answer is rejected (a number no tool produced)
    #    and which then recomputes before answering.
    rejected = _sample_run(
        "What are the total sales?",
        [
            _understanding("What are the total sales?"),
            _call("data_inspection", {"aspect": "overview"}, "look at the data", "start with inspection",
                  {"data_inspection": 0.95, "python_analysis": 0.5, "statistical_analysis": 0.05, "visualization": 0.05}),
            _answer("Total sales are 9,999.", interpretation="the overview does not include a sales total", source_steps=[1]),
            _call("python_analysis", {"code": "result = round(float(df['sales'].sum()), 1)"}, "compute the total from the data",
                  "the rejected answer was not backed by a computation", {"data_inspection": 0.1, "python_analysis": 0.95, "statistical_analysis": 0.05, "visualization": 0.05},
                  interpretation="the answer was rejected because 9,999 came from no tool"),
            _answer(
                "Total sales are 2054.2.",
                interpretation="the computation returned 2054.2",
                source_steps=[3],
                analysis={"measure_columns": ["sales"], "aggregation": "sum", "group_by": [], "count_unit": "rows"},
            ),
        ],
    )
    return {"trajectory_recovery": full, "trajectory_plot": plot, "trajectory_rejected_answer": rejected}


def write_fixtures(directory: Path = FIXTURE_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in build_fixtures().items():
        path = directory / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        written.append(path)
    return written


if __name__ == "__main__":
    import os
    import tempfile

    from evaluation.run_store import RUNS_DIR_ENV

    # These are scripted runs, not real ones: keep them out of outputs/runs.
    with tempfile.TemporaryDirectory() as scratch:
        os.environ[RUNS_DIR_ENV] = scratch
        for path in write_fixtures():
            print("wrote", path)
