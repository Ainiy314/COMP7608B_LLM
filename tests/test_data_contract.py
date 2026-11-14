import pandas as pd
import pytest

from tools.data_contract import validate_contract

DIGEST = "a" * 64


def contract(**rule):
    return {"schema_version": 1, "data_sha256": DIGEST, "rules": [
        {"rule_id": "r1", "column": "x", "source": {"verified": True,
         "path": "dictionary.json", "location": "x", "excerpt": "synthetic constraint"}, **rule}]}


def test_extreme_values_and_duplicate_indices_preserve_input():
    frame = pd.DataFrame({"x": [1, 2, 999999, -1]}, index=[0, 0, 0, 0])
    original = frame.copy(deep=True)
    result = validate_contract(frame, contract(kind="range", low=0, high=1000000), data_sha256=DIGEST)
    rows = result["rules"][0]["rows"]
    assert [r["source_position"] for r in rows] == [0, 1, 2, 3]
    assert [r["outcome"] for r in rows] == ["pass", "pass", "pass", "violation"]
    assert result["deletion_authorized"] is False
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("rule,values,expected", [
    ({"kind": "range", "low": 0, "high": 1, "include_low": False}, [0, 1, None], ["violation", "pass", "unknown"]),
    ({"kind": "type", "type": "number"}, ["12", 12, None], ["violation", "pass", "unknown"]),
    ({"kind": "nullable", "allowed": False}, ["", None, 1], ["violation", "violation", "pass"]),
])
def test_explicit_policies(rule, values, expected):
    result = validate_contract(pd.DataFrame({"x": values}), contract(**rule), data_sha256=DIGEST)
    assert [r["outcome"] for r in result["rules"][0]["rows"]] == expected


def test_comparison_and_invalid_metadata():
    frame = pd.DataFrame({"x": [1, 3], "y": [2, 2]})
    spec = contract(kind="compare", other_column="y", operator="le", unit="seconds")
    assert validate_contract(frame, spec, data_sha256=DIGEST)["rules"][0]["counts"]["violation"] == 1
    spec["rules"][0]["operator"] = "eval"
    assert validate_contract(frame, spec, data_sha256=DIGEST)["status"] == "invalid_contract"
    assert validate_contract(frame, None, data_sha256=DIGEST)["status"] == "no_contract"
    spec = contract(kind="type", type="number")
    spec["rules"][0]["source"]["verified"] = False
    assert validate_contract(frame, spec, data_sha256=DIGEST)["status"] == "invalid_contract"
    assert validate_contract(frame, contract(kind="type", type="number"), data_sha256="b" * 64)["status"] == "invalid_contract"


@pytest.mark.parametrize("second", [
    {"kind": "range", "low": 2, "high": 3},
    {"kind": "range", "low": 1, "high": 2, "include_low": False},
    {"kind": "type", "type": "string"},
])
def test_conflicting_declarations_are_rejected(second):
    spec = contract(kind="range", low=0, high=1)
    spec["rules"].append({**spec["rules"][0], **second, "rule_id": "r2"})
    assert validate_contract(pd.DataFrame({"x": [0]}), spec, data_sha256=DIGEST)["status"] == "invalid_contract"


def test_host_configured_tool_checks_original_frame_and_ignores_model_contract():
    from agent.state import AnalysisState
    from tools.verification import VerificationTool

    original = pd.DataFrame({"x": [1, 999999]})
    state = AnalysisState(task="synthetic", dataframe=original.iloc[:1].copy(), initial_dataframe=original.copy())
    tool = VerificationTool(data_contract=contract(kind="range", low=0, high=1000000), data_sha256=DIGEST)
    assert "contract_check" not in VerificationTool().input_schema["mode"]["enum"]
    result = tool.run(state, mode="contract_check", data_contract={"forged": True})
    assert result.ok and result.data["rules"][0]["counts"]["pass"] == 2
    assert result.data["deletion_authorized"] is False
    pd.testing.assert_frame_equal(state.initial_dataframe, original)
    assert not VerificationTool().run(state, mode="contract_check").ok


def test_loader_and_complete_audit(tmp_path):
    import hashlib
    import json
    from tools.data_contract import load_contract_data, write_audit

    data = tmp_path / "data.csv"
    data.write_text("x\n1\n999999\n", encoding="utf-8")
    (tmp_path / "dictionary.json").write_text("synthetic constraint", encoding="utf-8")
    spec = contract(kind="range", low=0, high=1000000)
    spec["data_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    metadata = tmp_path / "contract.json"
    metadata.write_text(json.dumps(spec), encoding="utf-8")
    frame, loaded, digest = load_contract_data(data, metadata, source_root=tmp_path)
    report = validate_contract(frame, loaded, data_sha256=digest)
    artifact = write_audit(report, tmp_path / "audit")
    from pathlib import Path
    payload = Path(artifact["audit_path"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == artifact["audit_sha256"]
    assert len(json.loads(payload)["rules"][0]["rows"]) == 2
    spec["rules"][0]["source"]["excerpt"] = "fabricated citation"
    metadata.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="excerpt"):
        load_contract_data(data, metadata, source_root=tmp_path)


def test_removal_evidence_and_review_abstention():
    from tools.data_contract import assess_removals
    from tests.test_verification_tool import _sensitive_state
    from agent.reviewer import ConsistentCandidateReviewer, CandidateReviewer
    from agent.llm import MockLLM

    frame = pd.DataFrame({"x": [1, 999999, -1]})
    spec = contract(kind="range", low=0, high=1000000)
    report = validate_contract(frame, spec, data_sha256=DIGEST)
    assert assess_removals(report, spec, [1])["status"] == "inconclusive"
    assert assess_removals(report, spec, [2])["status"] == "inconclusive"
    spec["rules"][0]["on_violation"] = "drop_row"
    assert assess_removals(report, spec, [2])["status"] == "eligible"
    assert assess_removals(report, spec, [])["status"] == "inconclusive"
    state, observation = _sensitive_state()
    observation.data["contract_evidence"] = {"status": "inconclusive"}
    for reviewer in (ConsistentCandidateReviewer, CandidateReviewer):
        llm = MockLLM(['{"choice":"A"}'])
        assert reviewer(llm).review(state, observation)["status"] == "inconclusive"
        assert not llm.calls


def test_sensitivity_contract_blocks_statistical_deletion(tmp_path):
    from tests.test_verification_tool import _sensitive_state
    from tools.verification import VerificationTool
    state, _ = _sensitive_state()
    spec = contract(kind="range", low=0, high=1000000)
    spec["rules"][0]["column"] = "cnt"
    tool = VerificationTool(data_contract=spec, data_sha256=DIGEST, audit_directory=tmp_path)
    result = tool.run(state, mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt")
    assert result.ok
    assert result.data["contract_evidence"]["status"] == "inconclusive"
    assert result.data["contract_evidence"]["artifact"]["audit_path"]


def test_required_contract_abstains_when_no_metadata_is_available():
    from tests.test_verification_tool import _sensitive_state
    from tools.verification import VerificationTool
    from evaluation.runner import load_experiment_config, build_system
    from agent.llm import MockLLM

    state, _ = _sensitive_state()
    result = VerificationTool(require_contract=True).run(
        state, mode="sensitivity", step=2, treatment="exclude_outliers", column="cnt")
    assert result.ok and result.data["contract_evidence"]["status"] == "inconclusive"
    config = load_experiment_config("configs/experiment_contract_review.json")
    # Avoid constructing a real reviewer client during offline wiring validation.
    from dataclasses import replace
    spec = config.systems[-1]
    spec = replace(spec, agent_config={**spec.agent_config, "candidate_review_enabled": False})
    system = build_system(spec, config, MockLLM(["unused"]))
    assert system.tools.get("verification").require_contract is True
