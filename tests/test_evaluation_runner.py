from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from agent.llm import LLMInterface, MockLLM
from baselines.no_tools import NoToolsBaseline
from evaluation.runner import (
    DEFAULT_CONFIG_PATH,
    ExperimentConfig,
    ExperimentConfigError,
    SystemSpec,
    build_system,
    load_experiment_config,
    run_experiment,
)
from evaluation.tasks import load_tasks


def _tasks(tmp_path: Path):
    path = tmp_path / "tasks.json"
    path.write_text(
        json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "T01",
                        "category": "data_exploration",
                        "question": "How many rows does the dataset have?",
                        "dataset": "data/sample.csv",
                        "ground_truth": {"type": "number", "value": 12},
                        "valid_tools": ["data_inspection", "python_analysis"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return load_tasks(path)


def _understanding() -> str:
    return json.dumps({"objective": "count rows", "expected_output": "a number", "candidate_operations": [], "ambiguities": []})


def _config(**overrides) -> ExperimentConfig:
    systems = [
        SystemSpec("no_tools", kind="no_tools"),
        SystemSpec("full_system", agent_config={"tool_selection_mode": "dynamic", "verification_enabled": True, "revision_enabled": True}),
    ]
    return ExperimentConfig(systems=systems, **overrides)


def test_shipped_experiment_config_is_valid_and_fixes_decision_d1():
    config = load_experiment_config(DEFAULT_CONFIG_PATH)
    names = [s.name for s in config.systems]
    assert names == [
        "no_tools",
        "fixed_no_verification",
        "dynamic_no_verification",
        "fixed_verification",
        "dynamic_verification_no_revision",
        "full_system",
    ]
    assert config.fixed_tool_sequence == ["data_inspection", "python_analysis"]
    assert build_system(config.systems[1], config, MockLLM(["x"])) is not None


def test_fixed_system_without_sequence_is_refused():
    config = load_experiment_config(DEFAULT_CONFIG_PATH)
    config.fixed_tool_sequence = None
    with pytest.raises(ExperimentConfigError, match="fixed_tool_sequence"):
        build_system(config.systems[1], config, MockLLM(["x"]))


def test_load_experiment_config_rejects_unknown_agent_fields(tmp_path: Path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"systems": [{"name": "x", "not_a_real_option": True}]}), encoding="utf-8")
    with pytest.raises(ExperimentConfigError, match="unknown AgentConfig fields"):
        load_experiment_config(path)


def test_run_experiment_runs_every_system_and_scores_answers(tmp_path: Path):
    responses = [
        "The table has 12 rows.",  # no_tools
        _understanding(),  # full_system: task understanding
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "count"}),
        json.dumps({"action": "final_answer", "final_answer": "The dataset has 12 rows.", "source_steps": [1], "reason": "done"}),
    ]
    records_path = tmp_path / "out" / "records.jsonl"
    records = run_experiment(_tasks(tmp_path), _config(), MockLLM(responses), records_path=records_path)

    assert [r.system for r in records] == ["no_tools", "full_system"]
    no_tools, full = records
    assert no_tools.attempts[0]["correct"] is True and no_tools.attempts[0]["verified"] is None
    assert no_tools.selected_tools == []
    assert full.attempts[0]["correct"] is True and full.attempts[0]["verified"] is True
    assert full.selected_tools == ["data_inspection"]
    assert full.cost["tool_calls"] == 1
    assert full.cost["llm"]["calls"] == 3
    assert full.trajectory["final_answer"] == "The dataset has 12 rows."

    lines = records_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["system"] for line in lines] == ["no_tools", "full_system"]


def test_run_experiment_records_recovery_after_a_rejected_first_answer(tmp_path: Path):
    responses = [
        _understanding(),
        json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "look"}),
        json.dumps({"action": "final_answer", "final_answer": "The dataset has 99 rows.", "source_steps": [1], "reason": "guess"}),  # ungrounded + wrong
        json.dumps({"action": "final_answer", "final_answer": "The dataset has 12 rows.", "source_steps": [1], "reason": "fixed"}),
    ]
    config = _config()
    config.systems = [config.systems[1]]
    [record] = run_experiment(_tasks(tmp_path), config, MockLLM(responses))

    assert [(a["correct"], a["verified"], a["accepted"]) for a in record.attempts] == [(False, False, False), (True, True, True)]
    from evaluation.metrics import summarize

    summary = summarize([record])
    assert summary["recovery"]["rate"] == 1.0
    assert summary["verification"]["detection_rate"] == 1.0
    assert summary["verification"]["false_alarm_rate"] == 0.0


def test_crashed_run_is_recorded_not_hidden(tmp_path: Path):
    class BrokenLLM(LLMInterface):
        def complete(self, system: str, user: str) -> str:
            raise RuntimeError("API down")

    config = _config()
    config.systems = [config.systems[0]]  # no_tools: one LLM call, which raises
    [record] = run_experiment(_tasks(tmp_path), config, BrokenLLM())

    assert record.error == "RuntimeError: API down"
    assert record.attempts == []


def test_run_experiment_fails_fast_when_a_fixed_system_lacks_its_sequence(tmp_path: Path):
    config = _config()
    config.systems.append(SystemSpec("fixed", agent_config={"tool_selection_mode": "fixed"}))
    llm = MockLLM(["unused"])
    with pytest.raises(ExperimentConfigError):
        run_experiment(_tasks(tmp_path), config, llm)
    assert llm.calls == []  # nothing was run, no API budget spent


def test_run_experiment_rejects_unknown_system_names(tmp_path: Path):
    with pytest.raises(ExperimentConfigError, match="unknown systems"):
        run_experiment(_tasks(tmp_path), _config(), MockLLM(["x"]), system_names=["nope"])


def test_fixed_system_runs_once_sequence_is_decided(tmp_path: Path):
    responses = [
        _understanding(),
        "The dataset has 12 rows.",  # fixed sequence exhausted -> best-effort answer
    ]
    config = _config(fixed_tool_sequence=["data_inspection"])
    config.systems = [SystemSpec("fixed_verification", agent_config={"tool_selection_mode": "fixed", "revision_enabled": False})]
    [record] = run_experiment(_tasks(tmp_path), config, MockLLM(responses))

    assert record.selected_tools == ["data_inspection"]
    assert record.attempts[0]["correct"] is True


def test_no_tools_baseline_only_shows_a_row_preview_and_makes_one_call():
    llm = MockLLM(["about 30 rows"])
    df = pd.DataFrame({"a": range(100)})
    state = NoToolsBaseline(llm, max_rows=5).run("How many rows?", df)

    [(system_prompt, user_prompt)] = llm.calls
    assert "WITHOUT running any code" in system_prompt
    assert "The table has 100 rows; the first 5" in user_prompt
    assert "\n4\n" in user_prompt and "\n5\n" not in user_prompt
    assert state.observations == [] and state.tool_selections == []
    assert state.final_answer == "about 30 rows"
    assert state.llm_usage["calls"] == 1


# ---- the tool-error retry limit: experiment-wide default, system entry wins -------------------


def _write_config(tmp_path: Path, top: dict, systems: list[dict]) -> Path:
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({**top, "systems": systems}), encoding="utf-8")
    return path


def _tool_error_limit(spec: SystemSpec, config: ExperimentConfig) -> tuple[int, int]:
    agent = build_system(spec, config, MockLLM(["x"]))
    return agent.config.max_tool_error_retries, agent.reviser.max_tool_error_retries


def test_tool_error_retries_default_to_two_when_nothing_is_configured(tmp_path: Path):
    config = load_experiment_config(_write_config(tmp_path, {}, [{"name": "a"}]))
    assert config.max_tool_error_retries == 2
    assert _tool_error_limit(config.systems[0], config) == (2, 2)
    assert _tool_error_limit(_config().systems[1], _config()) == (2, 2)


def test_an_experiment_wide_tool_error_limit_reaches_every_agent_system(tmp_path: Path):
    config = load_experiment_config(_write_config(tmp_path, {"max_tool_error_retries": 4}, [{"name": "a"}, {"name": "b"}]))
    assert [_tool_error_limit(spec, config) for spec in config.systems] == [(4, 4), (4, 4)]
    assert build_system(config.systems[0], config, MockLLM(["x"])).config.max_revisions == 2  # the other budget is untouched


def test_a_system_entry_overrides_the_experiment_wide_tool_error_limit(tmp_path: Path):
    systems = [{"name": "own", "max_tool_error_retries": 0}, {"name": "inherits"}]
    config = load_experiment_config(_write_config(tmp_path, {"max_tool_error_retries": 4}, systems))
    assert _tool_error_limit(config.systems[0], config) == (0, 0)
    assert _tool_error_limit(config.systems[1], config) == (4, 4)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True, None])
def test_an_invalid_tool_error_limit_is_refused_at_either_level(tmp_path: Path, bad):
    with pytest.raises(ExperimentConfigError, match="max_tool_error_retries must be an integer >= 0"):
        load_experiment_config(_write_config(tmp_path, {"max_tool_error_retries": bad}, [{"name": "a"}]))
    with pytest.raises(ExperimentConfigError, match="a: max_tool_error_retries must be an integer >= 0"):
        load_experiment_config(_write_config(tmp_path, {}, [{"name": "a", "max_tool_error_retries": bad}]))


def test_the_shipped_config_needs_no_new_key_and_keeps_its_behaviour():
    raw = json.loads(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    assert "max_tool_error_retries" not in raw
    assert all("max_tool_error_retries" not in system for system in raw["systems"])

    config = load_experiment_config(DEFAULT_CONFIG_PATH)
    agents = [s for s in config.systems if s.kind == "agent"]
    assert [_tool_error_limit(spec, config) for spec in agents] == [(2, 2)] * len(agents)
