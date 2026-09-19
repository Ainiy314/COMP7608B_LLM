from __future__ import annotations

from agent.state import AnalysisState
from tools.base import ToolResult, ToolStatus


def _fake_result(status=ToolStatus.SUCCESS, summary="ok", data=None, error=None):
    return ToolResult(tool_name="dummy", status=status, summary=summary, data=data or {}, error=error)


def test_initial_state_is_empty(sample_state: AnalysisState):
    assert sample_state.step_count == 0
    assert sample_state.observations == []
    assert sample_state.final_answer is None


def test_next_step_increments(sample_state: AnalysisState):
    assert sample_state.next_step() == 1
    assert sample_state.next_step() == 2
    assert sample_state.step_count == 2


def test_record_observation_appends_and_tracks_step(sample_state: AnalysisState):
    sample_state.next_step()
    obs = sample_state.record_observation("dummy", {"x": 1}, _fake_result(data={"n": 3}))
    assert obs.step == 1
    assert obs.tool_name == "dummy"
    assert obs.data == {"n": 3}
    assert sample_state.last_observation is obs
    assert sample_state.failures == []


def test_record_observation_error_populates_failures(sample_state: AnalysisState):
    sample_state.next_step()
    sample_state.record_observation("dummy", {}, _fake_result(status=ToolStatus.ERROR, error="boom"))
    assert len(sample_state.failures) == 1
    assert "boom" in sample_state.failures[0]


def test_record_verification_failure_adds_to_failures(sample_state: AnalysisState):
    sample_state.next_step()
    result = sample_state.record_verification(passed=False, reason="mismatch", method="recomputation")
    assert result.passed is False
    assert sample_state.last_verification is result
    assert any("mismatch" in f for f in sample_state.failures)


def test_record_revision_increments_revision_count(sample_state: AnalysisState):
    sample_state.next_step()
    sample_state.record_revision(trigger_reason="bad result", action="retry_tool", should_retry=True)
    assert sample_state.revision_count == 1
    assert sample_state.revisions[0].action == "retry_tool"
    assert sample_state.revisions[0].should_retry is True


def test_add_event_appends_and_tracks_step(sample_state: AnalysisState):
    from agent.events import EventType

    sample_state.next_step()
    event = sample_state.add_event(EventType.TOOL_STARTED, tool="dummy")
    assert event.step == 1
    assert sample_state.events == [event]


def test_observation_records_latency(sample_state: AnalysisState):
    sample_state.next_step()
    obs = sample_state.record_observation("dummy", {}, _fake_result(), latency_ms=12.5)
    assert obs.latency_ms == 12.5


def test_to_log_dict_is_json_serializable(sample_state: AnalysisState):
    import json

    sample_state.next_step()
    sample_state.record_tool_selection("dummy", "because", candidate_tools=["dummy"], arguments={"x": 1})
    sample_state.record_observation("dummy", {"x": 1}, _fake_result())
    sample_state.record_verification(passed=True, reason="fine", method="execution_status")
    sample_state.final_answer = "42"

    log = sample_state.to_log_dict()
    json.dumps(log)  # must not raise
    assert log["final_answer"] == "42"
    assert log["step_count"] == 1
    assert len(log["observations"]) == 1
    assert log["verifications"][0]["status"] == "PASS"
    assert "events" in log
    assert "dataframe" not in log
