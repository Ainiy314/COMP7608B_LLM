"""The four baselines as systems: one definition (configs/experiment.json), one
constructor (``evaluation.runner.build_system``), used by both the experiment
runner and the web API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.core import Agent, AgentConfig
from agent.llm import MockLLM
from backend.api import service
from backend.api.schemas import AnalyzeRequest, DatasetSource
from baselines.no_tools import NoToolsBaseline
from evaluation.runner import ExperimentConfigError, build_system, load_experiment_config

UI_SYSTEMS = ["no_tools", "fixed_no_verification", "dynamic_no_verification", "full_system"]


def test_ui_offers_the_four_baselines_in_order_with_labels():
    listing = service.list_systems()
    assert [s.name for s in listing.systems] == UI_SYSTEMS
    assert listing.default == "full_system"
    assert all(s.label and s.description for s in listing.systems)


def test_the_systems_endpoint_serves_the_same_list():
    from backend.api.main import app

    body = TestClient(app).get("/api/systems").json()
    assert [s["name"] for s in body["systems"]] == UI_SYSTEMS


def test_each_ui_system_is_built_as_the_baseline_it_claims_to_be():
    config = load_experiment_config()

    no_tools = build_system(_spec(config, "no_tools"), config, MockLLM(["x"]))
    assert isinstance(no_tools, NoToolsBaseline)

    fixed = build_system(_spec(config, "fixed_no_verification"), config, MockLLM(["x"]))
    assert isinstance(fixed, Agent)
    assert fixed.config.tool_selection_mode == "fixed"
    assert fixed.config.fixed_tool_sequence == ["data_inspection", "python_analysis"]
    assert fixed.config.verification_enabled is False

    dynamic = build_system(_spec(config, "dynamic_no_verification"), config, MockLLM(["x"]))
    assert dynamic.config.tool_selection_mode == "dynamic"
    assert dynamic.config.verification_enabled is False
    assert dynamic.config.revision_enabled is False

    full = build_system(_spec(config, "full_system"), config, MockLLM(["x"]))
    assert full.config.tool_selection_mode == "dynamic"
    assert full.config.verification_enabled is True
    assert full.config.revision_enabled is True


def test_full_system_is_exactly_the_default_agent_the_api_ran_before_systems_existed():
    config, spec = service.resolve_system("full_system")
    agent = build_system(spec, config, MockLLM(["x"]))
    assert agent.config == AgentConfig(max_steps=config.max_steps, max_revisions=config.max_revisions)


def test_unknown_system_is_rejected():
    with pytest.raises(ValueError, match="unknown system"):
        service.resolve_system("does_not_exist")


def test_request_overrides_change_one_run_without_touching_the_shipped_config():
    _, overridden = service.resolve_system("full_system", {"verification_enabled": False, "max_steps": None})
    assert overridden.agent_config["verification_enabled"] is False
    assert "max_steps" not in overridden.agent_config  # None means "keep the default"

    _, original = service.resolve_system("full_system")
    assert original.agent_config["verification_enabled"] is True


def test_no_tools_takes_no_agent_overrides():
    with pytest.raises(ExperimentConfigError, match="no agent settings"):
        service.resolve_system("no_tools", {"max_steps": 3})


def test_baseline_1_runs_without_tools():
    request = AnalyzeRequest(task="What is the total sales?", dataset=DatasetSource(kind="sample"), system="no_tools")
    body = service.run_analysis(request, llm=MockLLM(["About 42."]))

    assert body.system == "no_tools"
    assert body.system_label.startswith("B1")
    assert body.observations == []
    assert body.final_answer == "About 42."


def test_baseline_2_runs_the_fixed_order_and_nothing_else():
    # The LLM cannot produce valid arguments here, so the tools run with none;
    # what matters is which tools ran and in what order.
    request = AnalyzeRequest(task="Describe the dataset", dataset=DatasetSource(kind="sample"), system="fixed_no_verification")
    body = service.run_analysis(request, llm=MockLLM(["not json"]))

    assert body.system == "fixed_no_verification"
    assert [o.tool_name for o in body.observations] == ["data_inspection", "python_analysis"]
    assert body.verifications == []


def test_a_request_without_a_system_runs_the_proposed_system():
    request = AnalyzeRequest(task="Describe the dataset", dataset=DatasetSource(kind="sample"))
    body = service.run_analysis(request, llm=MockLLM(["not json"]))

    assert body.system == "full_system"
    assert body.system_label.startswith("B4")


def _spec(config, name):
    return next(s for s in config.systems if s.name == name)
