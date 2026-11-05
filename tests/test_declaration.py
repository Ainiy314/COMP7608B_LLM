"""Stage 3b (RELIABILITY.md 7.1): the analysis declaration.

The declaration status is a field of its own next to the answer's check
outcome. Only a contradiction backed by structured evidence changes the
outcome; a missing or unverifiable declaration is recorded and changes
nothing. Provenance (stage 2) is not touched."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agent.core import Agent, AgentConfig
from agent.declaration import (
    CONSISTENT,
    CONTRADICTED,
    MISSING,
    NOT_APPLICABLE,
    NOT_CHECKED,
    UNVERIFIABLE,
    check_declaration,
    columns_at_step,
    normalize_declaration,
    unchecked_declaration,
)
from agent.executor import ToolExecutor
from agent.llm import MockLLM
from agent.selector import ToolSelector
from agent.state import AnalysisState
from agent.verifier import Verifier
from tools.registry import ToolRegistry

DF = pd.DataFrame(
    {
        "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "w": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.5],
        "g": list("aabbabab"),
        "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        "unit_price": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
    }
)


def _state(df: pd.DataFrame = DF) -> AnalysisState:
    return AnalysisState(task="t", dataframe=df.copy(), initial_dataframe=df.copy(), dataset_info={})


def _step(state: AnalysisState, tool: str, **arguments):
    """One tool call and its step check, with the rollback the agent applies to a failed step."""
    state.next_step()
    observation = ToolExecutor(ToolRegistry()).execute(state, tool, arguments)
    check = Verifier().verify(state, observation)
    state.record_verification(
        passed=check.passed, reason=check.reason, method=check.method, evidence=check.evidence,
        confidence=check.confidence, outcome=check.outcome, issues=check.issues,
    )
    if check.outcome == "failure":
        state.rollback_working_dataframe(check.reason)
    return observation, check


def _ttest_state() -> tuple[AnalysisState, str]:
    state = _state()
    observation, _ = _step(state, "statistical_analysis", test="ttest_ind", columns=["v"], group_by="g")
    return state, f"The p-value is {observation.data['p_value']:.4f}."


def _python_state(code: str) -> tuple[AnalysisState, str]:
    state = _state()
    observation, check = _step(state, "python_analysis", code=code)
    assert check.outcome == "pass", check.reason
    return state, f"The result is {observation.data['value']}."


# ---- parsing ---------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "sum of sales", 3, ["sales"], {}, {"unknown": 1}, {"measure_columns": 5, "aggregation": ""}])
def test_an_unusable_declaration_is_no_declaration(raw):
    assert normalize_declaration(raw) is None


def test_a_declaration_keeps_its_usable_fields_and_drops_the_rest():
    raw = {
        "measure_columns": "sales",  # a single name is accepted
        "aggregation": "SUM",
        "group_by": ["region", "region", " ", 3],
        "filters": [{"column": "sales", "condition": "<= 10000"}, "not blank", {"nonsense": 1}, 7],
        "count_unit": " order_id ",
        "method": None,  # unusable: dropped, the rest stays
        "extra": "ignored",
    }
    assert normalize_declaration(raw) == {
        "measure_columns": ["sales"],
        "aggregation": "sum",
        "group_by": ["region"],
        "filters": [{"column": "sales", "condition": "<= 10000"}, {"column": None, "condition": "not blank"}],
        "count_unit": "order_id",
    }
    assert normalize_declaration({"aggregation": "weighted median"}) == {"aggregation": "other"}
    assert normalize_declaration({"group_by": []}) == {"group_by": []}  # "no grouping" is a declaration


def test_the_selector_parses_a_declaration_leniently_and_leaves_source_steps_alone():
    selector = ToolSelector(MockLLM(["x"]), ToolRegistry())
    answer = {"action": "final_answer", "final_answer": "It is 5.", "source_steps": [2, "3"], "reason": "done"}

    plain = selector._parse_and_validate(dict(answer))
    assert plain.analysis is None and plain.source_steps == [2, 3]

    declared = selector._parse_and_validate({**answer, "analysis": {"aggregation": "mean", "measure_columns": ["v"]}})
    assert declared.analysis == {"measure_columns": ["v"], "aggregation": "mean"}
    assert declared.source_steps == [2, 3]

    for malformed in ("mean of v", 3, [], {"aggregation": 5}):
        decision = selector._parse_and_validate({**answer, "analysis": malformed})
        assert decision.analysis is None and decision.final_answer == "It is 5."


def test_every_dynamic_system_is_asked_for_the_same_declaration():
    from agent.selector import _SELECTION_SYSTEM_PROMPT

    for field in ("measure_columns", "aggregation", "group_by", "filters", "count_unit", "method"):
        assert f'"{field}"' in _SELECTION_SYSTEM_PROMPT
    # One prompt for every dynamic system, whatever its verification and revision switches.
    for settings in ({}, {"verification_enabled": False, "revision_enabled": False}, {"revision_enabled": False}):
        agent = Agent(llm=MockLLM(["x"]), config=AgentConfig(**settings))
        assert isinstance(agent.selector, ToolSelector)
    fixed = Agent(llm=MockLLM(["x"]), config=AgentConfig(tool_selection_mode="fixed", fixed_tool_sequence=["data_inspection"]))
    assert not isinstance(fixed.selector, ToolSelector)  # the fixed baseline is not given the prompt


# ---- the four statuses -----------------------------------------------------------------------


def test_consistent_when_a_structured_call_agrees_with_every_declared_field():
    state, _ = _ttest_state()
    record = check_declaration(state, {"measure_columns": ["v"], "group_by": ["g"], "method": "ttest_ind"}, [1])

    assert record["status"] == CONSISTENT and record["contradictions"] == [] and record["checked_steps"] == [1]
    statuses = {name: entry["status"] for name, entry in record["fields"].items()}
    assert statuses == {
        "measure_columns": CONSISTENT, "group_by": CONSISTENT, "method": CONSISTENT,
        "aggregation": NOT_APPLICABLE, "filters": NOT_APPLICABLE, "count_unit": NOT_APPLICABLE,
    }
    # Other wordings that name the same test.
    for wording in ("Welch t-test", "t test", "ttest"):
        assert check_declaration(state, {"measure_columns": ["v"], "group_by": ["g"], "method": wording}, [1])["status"] == CONSISTENT


@pytest.mark.parametrize(
    "declared, field, fragment",
    [
        ({"method": "pearson correlation"}, "method", "the source step ran ttest_ind"),
        ({"measure_columns": ["w"]}, "measure_columns", "the source step's test received ['v']"),
        ({"group_by": ["price"]}, "group_by", "was grouped by 'g'"),
        ({"measure_columns": ["revenue"]}, "measure_columns", "the source step's test received ['v']"),
    ],
)
def test_contradicted_when_a_structured_call_says_otherwise(declared, field, fragment):
    state, _ = _ttest_state()
    record = check_declaration(state, declared, [1])
    assert record["status"] == CONTRADICTED
    assert record["fields"][field]["status"] == CONTRADICTED
    assert fragment in record["contradictions"][0] and record["contradictions"][0].startswith(f"{field}: ")
    assert record["reasons"] == record["contradictions"]


def test_a_loosely_worded_declaration_is_not_a_contradiction():
    """Found at acceptance: an honest declaration is often not written in exact
    column names. None of these may send a correct answer back."""
    # A structured call: the same name up to case and separators agrees; a
    # shortened name or "no grouping" is too vague to confirm or to contradict.
    df = DF.rename(columns={"v": "satisfaction_score", "g": "department"})
    state = _state(df)
    _step(state, "statistical_analysis", test="ttest_ind", columns=["satisfaction_score"], group_by="department")
    exact = {"measure_columns": ["Satisfaction Score"], "group_by": ["Department"], "method": "t-test"}
    assert check_declaration(state, exact, [1])["status"] == CONSISTENT
    for vague in (
        {"measure_columns": ["satisfaction"], "group_by": ["department"], "method": "ttest_ind"},
        {"measure_columns": ["satisfaction_score"], "group_by": [], "method": "ttest_ind"},
        {"measure_columns": ["satisfaction_score"], "group_by": ["department name"], "method": "ttest_ind"},
    ):
        record = check_declaration(state, vague, [1])
        assert record["status"] == UNVERIFIABLE and record["contradictions"] == [], vague
    assert check_declaration(state, {"group_by": ["region"]}, [1])["fields"]["group_by"]["status"] == CONTRADICTED  # another column

    # Free code: a description in words, or a name that is not a column, proves nothing.
    state, _ = _python_state("result = int(df['v'].nunique())")
    for loose in (
        {"count_unit": "distinct v"},
        {"count_unit": "orders"},
        {"measure_columns": ["number of orders"]},
        {"filters": [{"column": "dept", "condition": "= a"}]},
    ):
        record = check_declaration(state, loose, [1])
        assert record["status"] == UNVERIFIABLE and record["contradictions"] == [], loose
        assert record["unknown_columns"]  # kept as a hint


def test_a_method_that_names_no_test_is_unverifiable_not_contradicted():
    state, _ = _ttest_state()
    record = check_declaration(state, {"measure_columns": ["v"], "group_by": ["g"], "method": "significance testing"}, [1])
    assert record["status"] == UNVERIFIABLE and record["fields"]["method"]["status"] == UNVERIFIABLE
    assert record["contradictions"] == []


def test_free_code_is_unverifiable_whether_or_not_the_code_mentions_the_column():
    """The name in the code, only in a comment, or nowhere: the status is the
    same, because text is a hint and not evidence. Only the hint differs."""
    cases = {
        "result = float(df['price'].sum())": True,
        "# price is the measure\nresult = float(df.iloc[:, 3].sum())": True,  # only in a comment: still just a hint
        "result = float(df.iloc[:, 3].sum())": False,
    }
    for code, mentioned in cases.items():
        state, _ = _python_state(code)
        record = check_declaration(state, {"measure_columns": ["price"], "aggregation": "sum"}, [1])
        assert record["status"] == UNVERIFIABLE, code
        assert record["fields"]["measure_columns"]["status"] == UNVERIFIABLE
        assert record["fields"]["aggregation"]["status"] == UNVERIFIABLE
        assert record["text_match"] == {"price": mentioned}, code
        assert record["contradictions"] == []


def test_a_column_name_is_matched_as_a_whole_word():
    state, _ = _python_state("result = float(df['unit_price'].sum())")
    record = check_declaration(state, {"measure_columns": ["price"]}, [1])
    assert record["text_match"] == {"price": False}  # "unit_price" is another column
    assert record["status"] == UNVERIFIABLE  # "price" exists in the data, so nothing is contradicted

    record = check_declaration(state, {"measure_columns": ["unit_price"]}, [1])
    assert record["text_match"] == {"unit_price": True}


def test_free_code_is_never_contradicted_an_unknown_column_is_only_a_hint():
    state, _ = _python_state("result = float(df['price'].sum())")
    record = check_declaration(state, {"measure_columns": ["revenue"], "aggregation": "sum"}, [1])
    assert record["status"] == UNVERIFIABLE and record["contradictions"] == []
    assert record["unknown_columns"] == ["revenue"]  # not in the data, the code or the output

    # A name the step's own code uses, or returns (a SQL alias), is not unknown.
    state, _ = _python_state("revenue = df['price'] * df['v']\nresult = float(revenue.sum())")
    assert check_declaration(state, {"measure_columns": ["revenue"]}, [1])["unknown_columns"] == []
    state = _state()
    _step(state, "sql_analysis", query="SELECT g, SUM(price * v) AS revenue FROM data GROUP BY g")
    record = check_declaration(state, {"measure_columns": ["revenue"], "group_by": ["g"]}, [1])
    assert record["status"] == UNVERIFIABLE and record["unknown_columns"] == []


def test_a_column_added_upstream_exists_and_a_rolled_back_one_does_not():
    state = _state()
    _step(state, "python_analysis", code="df['profit'] = df['price'] - df['unit_price']\nresult = len(df)")
    _step(state, "statistical_analysis", test="describe_ci", columns=["profit"])
    assert "profit" in columns_at_step(state, 2) and "profit" not in columns_at_step(state, 1)
    record = check_declaration(state, {"measure_columns": ["profit"], "group_by": [], "method": "describe_ci"}, [2])
    assert record["status"] == CONSISTENT

    # The step that added the column failed its check, so its change was undone.
    state = _state()
    _, failed = _step(state, "python_analysis", code="df['profit'] = df['price'] - df['unit_price']\nresult = float('nan')")
    assert failed.outcome == "failure" and state.working_frame_changes[0]["rolled_back"]
    _step(state, "python_analysis", code="result = float(df.iloc[:, 3].sum())")
    assert "profit" not in columns_at_step(state, 2)
    record = check_declaration(state, {"measure_columns": ["profit"]}, [2])
    assert record["unknown_columns"] == ["profit"] and record["status"] == UNVERIFIABLE


def test_missing_when_nothing_was_declared():
    state, _ = _ttest_state()
    record = check_declaration(state, None, [1])
    assert record["status"] == MISSING and record["declared"] is None
    assert {entry["status"] for entry in record["fields"].values()} == {MISSING}


def test_a_field_left_out_makes_the_declaration_unverifiable_and_is_named():
    state, _ = _ttest_state()
    record = check_declaration(state, {"method": "ttest_ind"}, [1])
    assert record["status"] == UNVERIFIABLE
    assert record["fields"]["method"]["status"] == CONSISTENT and record["fields"]["measure_columns"]["status"] == MISSING
    assert "not declared: measure_columns, group_by" in record["reasons"]


def test_nothing_is_checked_without_a_verified_source_step():
    state, _ = _ttest_state()
    record = check_declaration(state, {"method": "pearsonr"}, [])
    assert record["status"] == UNVERIFIABLE and record["checked_steps"] == [] and record["contradictions"] == []


def test_a_mix_of_a_test_and_free_code_is_not_judged_by_the_test_alone():
    state = _state()
    _step(state, "statistical_analysis", test="ttest_ind", columns=["v"], group_by="g")
    _step(state, "python_analysis", code="result = float(df['v'].corr(df['w']))")
    record = check_declaration(state, {"method": "pearson correlation", "measure_columns": ["v", "w"]}, [1, 2])
    assert record["status"] == UNVERIFIABLE and record["contradictions"] == []


# ---- effect on the answer --------------------------------------------------------------------


def test_only_a_contradiction_changes_the_answers_outcome():
    state, answer = _ttest_state()
    baseline = Verifier().verify_final(state, answer, [1])  # stage 2: no declaration
    assert baseline.outcome == "pass" and baseline.evidence["declaration"]["status"] == MISSING

    unchanged = {
        MISSING: None,
        UNVERIFIABLE: {"method": "significance testing"},
        CONSISTENT: {"measure_columns": ["v"], "group_by": ["g"], "method": "ttest_ind"},
    }
    for status, analysis in unchanged.items():
        result = Verifier().verify_final(state, answer, [1], analysis)
        assert result.evidence["declaration"]["status"] == status
        assert (result.outcome, result.method, result.reason, result.issues) == (
            baseline.outcome, baseline.method, baseline.reason, baseline.issues,
        ), status
        assert "analysis_declaration" not in result.method  # it took no part: neither a pass nor a failure
        assert result.evidence["provenance"] == baseline.evidence["provenance"]

    contradicted = Verifier().verify_final(state, answer, [1], {"method": "pearson correlation"})
    assert contradicted.outcome == "failure" and contradicted.method == "analysis_declaration"
    assert contradicted.blocks_answer
    assert "the declared analysis contradicts the run record" in contradicted.reason
    assert contradicted.evidence["declaration"]["status"] == CONTRADICTED
    assert contradicted.evidence["provenance"] == baseline.evidence["provenance"]  # provenance is untouched


def test_an_unverifiable_declaration_does_not_rescue_or_sink_an_answer_whose_source_is_undetermined():
    state, answer = _python_state("result = float(df['price'].sum())")
    baseline = Verifier().verify_final(state, answer, None)  # no source declared: unable to check
    with_declaration = Verifier().verify_final(state, answer, None, {"measure_columns": ["price"], "aggregation": "sum"})
    assert baseline.outcome == with_declaration.outcome == "unable_to_check"
    assert with_declaration.evidence["declaration"]["status"] == UNVERIFIABLE
    assert with_declaration.reason == baseline.reason


def test_the_declaration_check_can_be_switched_off():
    state, answer = _ttest_state()
    result = Verifier(disabled={"analysis_declaration"}).verify_final(state, answer, [1], {"method": "pearson correlation"})
    assert result.outcome == "pass"
    assert result.evidence["declaration"]["status"] == NOT_CHECKED
    assert unchecked_declaration(None)["status"] == MISSING and unchecked_declaration({"method": "x"})["status"] == NOT_CHECKED


# ---- in a run --------------------------------------------------------------------------------


def _understanding() -> str:
    return json.dumps({"objective": "compare groups", "expected_output": "a p-value", "candidate_operations": [], "ambiguities": []})


def _ttest_call() -> str:
    arguments = {"test": "ttest_ind", "columns": ["v"], "group_by": "g"}
    return json.dumps({"action": "call_tool", "tool": "statistical_analysis", "arguments": arguments, "reason": "test"})


def _p_value() -> float:
    state, _ = _ttest_state()
    return state.observations[0].data["p_value"]


def _final(analysis: dict | None = None, declare: bool = True) -> str:
    payload = {"action": "final_answer", "final_answer": f"The p-value is {_p_value():.4f}.", "source_steps": [1], "reason": "done"}
    if declare:
        payload["analysis"] = analysis
    return json.dumps(payload)


GOOD = {"measure_columns": ["v"], "group_by": ["g"], "method": "ttest_ind"}
BAD = {"measure_columns": ["v"], "group_by": ["g"], "method": "pearson correlation"}


def _run(responses: list[str], **settings) -> tuple[AnalysisState, MockLLM]:
    llm = MockLLM(responses)
    return Agent(llm=llm, config=AgentConfig(**settings)).run("Do the groups differ in v?", DF.copy()), llm


def test_a_contradicted_declaration_is_sent_back_once_and_draws_on_the_check_budget():
    state, llm = _run([_understanding(), _ttest_call(), _final(BAD), _final(GOOD)])

    rejected, accepted = state.answer_attempts
    assert not rejected.accepted and rejected.outcome == "failure" and rejected.declaration["status"] == CONTRADICTED
    assert accepted.accepted and accepted.outcome == "pass" and accepted.declaration["status"] == CONSISTENT
    assert rejected.provenance["status"] == "verified"  # the source was fine; only the declaration was not

    [revision] = state.revisions
    assert (revision.action, revision.trigger, revision.budget) == ("correct_analysis_declaration", "check_failure", "check")
    assert (state.check_revisions, state.tool_error_retries) == (1, 0)
    assert "declared method 'pearson correlation', but the source step ran ttest_ind" in state.summary_for_llm()
    assert len(llm.calls) == 4


@pytest.mark.parametrize("final, status", [(_final(declare=False), MISSING), (_final(None), MISSING), (_final({"method": "some test"}), UNVERIFIABLE), (_final(GOOD), CONSISTENT)])
def test_a_declaration_that_is_not_contradicted_costs_no_call_and_changes_no_outcome(final, status):
    """With no declaration the run is exactly the stage 2 run: same outcome,
    same number of model calls, no revision."""
    state, llm = _run([_understanding(), _ttest_call(), final])
    [attempt] = state.answer_attempts
    assert attempt.declaration["status"] == status
    assert (attempt.outcome, attempt.verified, attempt.accepted) == ("pass", True, True)
    assert attempt.provenance["status"] == "verified"
    assert state.revisions == [] and state.check_revisions == 0
    assert len(llm.calls) == 3


def test_a_system_without_verification_keeps_the_declaration_and_checks_nothing():
    state, llm = _run([_understanding(), _ttest_call(), _final(BAD)], verification_enabled=False, revision_enabled=False)
    [attempt] = state.answer_attempts
    assert attempt.outcome == "unchecked" and attempt.accepted
    assert attempt.declaration["status"] == NOT_CHECKED and attempt.declaration["declared"]["method"] == "pearson correlation"
    assert len(llm.calls) == 3

    state, _ = _run([_understanding(), _ttest_call(), _final(declare=False)], verification_enabled=False, revision_enabled=False)
    assert state.answer_attempts[0].declaration["status"] == MISSING


def test_with_revision_off_a_contradicted_answer_is_returned_with_its_failure():
    state, llm = _run([_understanding(), _ttest_call(), _final(BAD)], revision_enabled=False)
    [attempt] = state.answer_attempts
    assert attempt.accepted and attempt.outcome == "failure" and attempt.verified is False
    assert attempt.declaration["status"] == CONTRADICTED and state.revisions == []
    assert len(llm.calls) == 3


def test_answers_that_cannot_declare_are_recorded_as_missing():
    # The fixed baseline: its answer is synthesized by a separate call, with nothing declared.
    llm = MockLLM([_understanding(), "The dataset has 8 rows."])
    config = AgentConfig(tool_selection_mode="fixed", fixed_tool_sequence=["data_inspection"])
    state = Agent(llm=llm, config=config).run("How many rows?", DF.copy())
    assert state.answer_attempts[-1].declaration["status"] == MISSING

    # The step budget runs out: a best-effort answer no check ran on.
    inspect = json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "look"})
    state, _ = _run([_understanding(), inspect, "Best effort: 8 rows."], max_steps=1)
    [attempt] = state.answer_attempts
    assert attempt.origin == "max_steps" and attempt.declaration["status"] == MISSING


# ---- records and metrics ---------------------------------------------------------------------


def test_the_declaration_reaches_the_trajectory_the_run_record_and_the_events():
    from agent.trajectory import build_trajectory, final_answer_summary
    from evaluation.run_store import summarize_run

    state, _ = _run([_understanding(), _ttest_call(), _final(BAD), _final(GOOD)])

    assert final_answer_summary(state)["declaration"]["status"] == CONSISTENT
    final_steps = [s for s in build_trajectory(state) if s.step_type == "final_answer"]
    assert [s.answer["declaration"]["status"] for s in final_steps] == [CONTRADICTED, CONSISTENT]

    log = state.to_log_dict()
    assert [a["declaration"]["status"] for a in log["answer_attempts"]] == [CONTRADICTED, CONSISTENT]
    summary = summarize_run(log)
    assert summary["final_answer"]["declaration"] == {"status": CONSISTENT, "declared": True, "reasons": []}
    assert summary["answers"][0]["declaration"]["status"] == CONTRADICTED

    statuses = [e.metadata.get("declaration_status") for e in state.events if e.event_type.value == "FINAL_RESULT"]
    assert statuses == [CONSISTENT]


def test_a_run_saved_before_declarations_existed_reads_as_not_recorded():
    from evaluation.run_store import summarize_run

    state, _ = _run([_understanding(), _ttest_call(), _final(GOOD)])
    log = state.to_log_dict()
    for attempt in log["answer_attempts"]:
        del attempt["declaration"]
    assert summarize_run(log)["final_answer"]["declaration"] == {"status": "not_recorded", "declared": None, "reasons": []}


def test_the_runner_and_the_metrics_count_declarations(tmp_path):
    from evaluation.metrics import analysis_declarations, summarize_by
    from evaluation.runner import ExperimentConfig, SystemSpec, run_experiment
    from evaluation.tasks import load_tasks

    path = tmp_path / "tasks.json"
    task = {
        "task_id": "T01", "category": "data_exploration", "question": "How many rows does the dataset have?",
        "dataset": "data/sample.csv", "ground_truth": {"type": "number", "value": 12},
    }
    path.write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    inspect = json.dumps({"action": "call_tool", "tool": "data_inspection", "arguments": {"aspect": "overview"}, "reason": "count"})
    answer = {"action": "final_answer", "final_answer": "The dataset has 12 rows.", "source_steps": [1], "reason": "done"}
    responses = [
        "The table has 12 rows.",  # no_tools
        _understanding(), inspect, json.dumps({**answer, "analysis": {"aggregation": "count", "count_unit": "rows"}}),
    ]
    config = ExperimentConfig(systems=[SystemSpec("no_tools", kind="no_tools"), SystemSpec("full_system")])
    records = run_experiment(load_tasks(path), config, MockLLM(responses))
    by_system = summarize_by(records)

    full = records[1].attempts[0]
    assert (full["declaration_status"], full["analysis_declared"]) == (UNVERIFIABLE, True)
    assert by_system["full_system"]["analysis_declarations"] == {
        "n_answers": 1, "n_declared": 1, "declaration_missing_rate": 0.0, "declaration_status_counts": {UNVERIFIABLE: 1},
    }
    # The no-tools baseline has no declaration record at all: it is not counted as "missing".
    assert records[0].attempts[0]["analysis_declared"] is None
    assert by_system["no_tools"]["analysis_declarations"]["n_answers"] == 0

    def attempt(declared, status, origin="selector"):
        return {"answer": "x", "accepted": True, "correct": True, "origin": origin, "analysis_declared": declared, "declaration_status": status}

    from evaluation.metrics import RunRecord

    def run(attempts):
        return RunRecord(task_id="T", category="aggregation", system="s", repeat=0, seed=0, valid_tools=[], attempts=attempts)

    runs = [
        run([attempt(True, CONTRADICTED), attempt(True, CONSISTENT)]),
        run([attempt(False, MISSING)]),
        run([attempt(True, UNVERIFIABLE)]),
        run([attempt(False, MISSING, origin="max_steps")]),  # synthesized: cannot declare, not counted
        run([{"answer": "old", "verified": True, "accepted": True, "correct": True}]),  # no record, not counted
    ]
    result = analysis_declarations(runs)
    assert (result["n_answers"], result["n_declared"]) == (4, 3)
    assert result["declaration_missing_rate"] == pytest.approx(0.25)
    assert result["declaration_status_counts"] == {CONSISTENT: 1, CONTRADICTED: 1, MISSING: 1, UNVERIFIABLE: 1}
    assert analysis_declarations([]) == {
        "n_answers": 0, "n_declared": 0, "declaration_missing_rate": None, "declaration_status_counts": {},
    }
