"""LLM_PROVIDER=demo: a multi-step trajectory through the real backend pipeline."""

from __future__ import annotations

import pytest

from agent.demo_llm import DemoLLM
from agent.llm import build_llm_from_env
from backend.api import service
from backend.api.schemas import AnalyzeRequest, DatasetSource


@pytest.fixture(scope="module")
def response():
    request = AnalyzeRequest(task="Do Electronics and Grocery differ in satisfaction?", dataset=DatasetSource(kind="sample"))
    return service.run_analysis(request, llm=DemoLLM())


def test_provider_is_selectable_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    assert isinstance(build_llm_from_env(), DemoLLM)


def test_demo_run_shows_every_step_kind_the_page_renders(response):
    steps = [(s.step_index, s.title, s.status) for s in response.trajectory]
    assert steps == [
        (0, "Task Understanding", "completed"),
        (1, "Data Inspection", "completed"),
        (2, "Python Analysis", "completed"),
        (3, "Statistical Analysis", "failed"),  # a real tool error: the column name is wrong
        (4, "Statistical Analysis", "completed"),  # the corrected retry, after the revision
        (5, "Visualization", "completed"),
        (6, "Final Answer", "completed"),
    ]


def test_every_choice_carries_a_candidate_evaluation_and_the_failure_causes_a_revision(response):
    for step in response.trajectory:
        if step.step_type == "tool_action":
            assert [c.tool for c in step.selection.candidates] == ["data_inspection", "python_analysis", "sql_analysis", "statistical_analysis", "visualization"]
    failed = response.trajectory[3]
    assert "unknown columns" in failed.error
    assert failed.revision.action == "retry_with_corrected_arguments"
    assert response.trajectory[4].arguments["columns"] == ["satisfaction"]


def test_the_agent_reacts_to_real_tool_output_and_the_answer_is_verified(response):
    interpretations = [s.observation.interpretation for s in response.trajectory if s.observation]
    assert any("scalar" in i or "series" in i or "rows=12" in i for i in interpretations)  # read from real results
    assert response.answer.verified is True and "p = " in response.answer.text
    plot = response.trajectory[5]
    assert plot.observation.artifacts[0].startswith("/artifacts/box_")
