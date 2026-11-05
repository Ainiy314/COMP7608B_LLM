"""Analysis declaration (RELIABILITY.md 7.1): what the model says about *how*
an answer was computed, checked against the run record.

With a final answer the model may write an ``analysis`` object: the columns
it measured, the aggregation, grouping, filters, the counting unit and the
statistical method. Like ``source_steps`` this is a statement to be checked,
never evidence.

Which steps an answer rests on, and whether they returned the numbers it
states, is the provenance check's question (``agent/provenance.py``); nothing
here repeats or changes it. This module looks only at the declaration, and
only against the source steps provenance verified.

The result is a *declaration status*, a field of its own next to the answer's
check outcome:

* ``contradicted``  -- structured evidence says otherwise;
* ``unverifiable``  -- something was declared that the record can neither
  confirm nor refute (the usual case when the source is free code);
* ``missing``       -- nothing was declared;
* ``consistent``    -- structured evidence agrees with every declared field;
* ``not_checked``   -- a declaration was kept but no check ran on it.

Only ``contradicted`` affects the answer (the caller turns it into a failed
check). The other statuses are recorded and change nothing: they are neither
a pass nor a failure.

The only evidence that can contradict a declaration is structured: the
arguments of a ``statistical_analysis`` call, which say exactly which test ran
on which columns. Everything else is kept as a hint and decides nothing:

* ``text_match`` -- whether a declared name occurs in the text of a snippet or
  query. A name can sit in a comment, be part of a longer name, or be used
  without being written.
* ``unknown_columns`` -- declared names that are neither a column of the data
  a source step ran on (from the data-change log) nor mentioned or returned by
  a source step. A model may describe a measure loosely ("orders", "number of
  orders") or name a column the step derived, so an unknown name is not proof
  that the declaration is wrong.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from agent.provenance import step_output
from tools.base import ToolStatus

if TYPE_CHECKING:
    from agent.state import AnalysisState, Observation

CHECK_NAME = "analysis_declaration"

CONTRADICTED = "contradicted"
UNVERIFIABLE = "unverifiable"
MISSING = "missing"
CONSISTENT = "consistent"
NOT_CHECKED = "not_checked"
NOT_APPLICABLE = "not_applicable"  # for one field only: it has no meaning for this kind of source step

FIELDS = ("measure_columns", "aggregation", "group_by", "filters", "count_unit", "method")
AGGREGATIONS = ("sum", "mean", "count", "count_distinct", "ratio", "other")

_STRUCTURED_TOOL = "statistical_analysis"
_NOT_FOR_TESTS = ("aggregation", "filters", "count_unit")
_FREE_CODE_KEYS = ("code", "query")
# A declared method is compared with the test a structured call ran only when
# its wording names one of the four tests; anything else stays unverifiable.
_METHOD_WORDS = (
    ("pearsonr", ("pearson", "correlation")),
    ("chi2_contingency", ("chi2", "chi-square", "chi square", "chi-squared", "chi squared", "chisquare")),
    ("ttest_ind", ("ttest", "t-test", "t test", "welch")),
    ("describe_ci", ("describe_ci", "confidence interval", "mean ci")),
)


def normalize_declaration(raw: Any) -> dict[str, Any] | None:
    """The model's ``analysis`` object with only the usable fields, or ``None``
    when it declared nothing usable. Never raises: a malformed declaration is
    no declaration, and a malformed field is a missing field."""
    if not isinstance(raw, dict):
        return None
    declared: dict[str, Any] = {}
    for key in ("measure_columns", "group_by"):
        if key in raw:
            names = _names(raw[key])
            if names is not None:
                declared[key] = names
    for key in ("aggregation", "count_unit", "method"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            declared[key] = value.strip()
    if "aggregation" in declared:
        declared["aggregation"] = declared["aggregation"].lower()
        if declared["aggregation"] not in AGGREGATIONS:
            declared["aggregation"] = "other"
    if "filters" in raw:
        filters = _filters(raw["filters"])
        if filters is not None:
            declared["filters"] = filters
    return declared or None


def unchecked_declaration(declared: dict[str, Any] | None) -> dict[str, Any]:
    """The record of a declaration no check ran on (verification off, or the
    answer was synthesized when the steps ran out). Nothing declared is
    ``missing`` whatever the system."""
    return {
        "declared": dict(declared) if declared else None,
        "status": NOT_CHECKED if declared else MISSING,
        "checked_steps": [],
        "fields": {},
        "contradictions": [],
        "text_match": {},
        "unknown_columns": [],
        "reasons": [],
    }


def check_declaration(
    state: "AnalysisState", declared: dict[str, Any] | None, verified_source_steps: list[int]
) -> dict[str, Any]:
    """Check ``declared`` against the verified source steps and return the
    declaration record: the status of every field, the overall status, and
    why. ``verified_source_steps`` comes from the provenance check."""
    record = unchecked_declaration(declared)
    if not declared:
        record["fields"] = {name: _field(MISSING) for name in FIELDS}
        return record

    sources = [o for o in state.observations if o.step in verified_source_steps and o.status is ToolStatus.SUCCESS]
    record["checked_steps"] = sorted(o.step for o in sources)
    if not sources:
        reason = "no source step was verified, so there is nothing to check the declaration against"
        record["fields"] = {name: _field(UNVERIFIABLE if name in declared else MISSING, reason) for name in FIELDS}
        record["status"] = UNVERIFIABLE
        record["reasons"] = [reason]
        return record

    fields = {name: _field(MISSING) for name in FIELDS if name not in declared}
    all_structured = all(o.tool_name == _STRUCTURED_TOOL for o in sources)
    if all_structured:
        fields.update(_against_structured_calls(declared, sources))
    else:
        reason = "a source step is not a structured statistical call; the record cannot show which columns or method it used"
        fields.update({name: _field(UNVERIFIABLE, reason) for name in declared})

    # Hints only (see the module docstring): neither changes a status.
    columns = _declared_columns(declared)
    record["text_match"] = {column: _mentioned_in_text(column, sources) for column in columns if not all_structured}
    record["unknown_columns"] = [column for column in columns if _absent_everywhere(state, column, sources)]

    record["fields"] = {name: fields[name] for name in FIELDS}
    record["contradictions"] = [
        f"{name}: {entry['reasons'][0]}" for name, entry in record["fields"].items() if entry["status"] == CONTRADICTED
    ]
    statuses = {entry["status"] for entry in record["fields"].values()}
    if CONTRADICTED in statuses:
        record["status"] = CONTRADICTED
        record["reasons"] = list(record["contradictions"])
    elif statuses <= {CONSISTENT, NOT_APPLICABLE}:
        record["status"] = CONSISTENT
    else:
        record["status"] = UNVERIFIABLE
        record["reasons"] = sorted({r for entry in record["fields"].values() for r in entry["reasons"]})
        not_declared = [name for name, entry in record["fields"].items() if entry["status"] == MISSING]
        if not_declared:
            record["reasons"].append(f"not declared: {', '.join(not_declared)}")
    return record


def columns_by_field(declared: dict[str, Any]) -> dict[str, list[str]]:
    """The column names each declared field refers to."""
    by_field: dict[str, list[str]] = {}
    for key in ("measure_columns", "group_by"):
        if declared.get(key):
            by_field[key] = list(declared[key])
    filter_columns = [f["column"] for f in declared.get("filters", []) if f.get("column")]
    if filter_columns:
        by_field["filters"] = filter_columns
    unit = declared.get("count_unit")
    if unit and unit.lower() not in ("rows", "row"):
        by_field["count_unit"] = [unit]
    return by_field


# ---- structured calls ------------------------------------------------------------------------


def _against_structured_calls(declared: dict[str, Any], sources: list["Observation"]) -> dict[str, dict[str, Any]]:
    """Every source step is a ``statistical_analysis`` call, whose arguments
    say exactly which test ran on which columns. A field is contradicted only
    when it disagrees with every one of those calls."""
    # Declared or not, these three say nothing about a statistical test.
    not_applicable = _field(NOT_APPLICABLE, "a statistical test has no aggregation, filter or counting unit of its own")
    results: dict[str, dict[str, Any]] = {name: dict(not_applicable) for name in _NOT_FOR_TESTS}
    for name in declared:
        if name in _NOT_FOR_TESTS:
            continue
        verdicts = [_compare_with_call(name, declared[name], o.tool_input) for o in sources]
        statuses = [status for status, _ in verdicts]
        if CONSISTENT in statuses:
            results[name] = _field(CONSISTENT)
        elif all(status == CONTRADICTED for status in statuses):
            results[name] = _field(CONTRADICTED, "; ".join(reason for _, reason in verdicts))
        else:
            results[name] = _field(UNVERIFIABLE, "; ".join(reason for status, reason in verdicts if status == UNVERIFIABLE))
    return results


def _compare_with_call(name: str, value: Any, arguments: dict[str, Any]) -> tuple[str, str]:
    test = str(arguments.get("test", ""))
    columns = [str(c) for c in arguments.get("columns") or []]
    grouped_by = arguments.get("group_by") or None
    if name == "method":
        named = _named_test(value)
        if named is None:
            return UNVERIFIABLE, f"the declared method {value!r} does not name one of the tool's tests"
        if named == test:
            return CONSISTENT, ""
        return CONTRADICTED, f"declared method {value!r}, but the source step ran {test}"
    if name == "measure_columns":
        allowed = columns + ([str(grouped_by)] if grouped_by else [])
        if not value:
            return UNVERIFIABLE, "no measure column was declared for a test that received some"
        matches = [_name_match(c, allowed) for c in value]
        if "none" in matches:
            extra = [c for c, match in zip(value, matches) if match == "none"]
            return CONTRADICTED, f"declared measure column(s) {extra}, but the source step's test received {columns}"
        if "loose" in matches:
            return UNVERIFIABLE, f"the declared measure column(s) {value} only loosely match the test's columns {columns}"
        return CONSISTENT, ""
    # group_by
    if grouped_by:
        if not value:
            # "No grouping" may mean "no GROUP BY": too ambiguous to count against the declaration.
            return UNVERIFIABLE, f"no grouping was declared, and the source step's test compared groups of {grouped_by!r}"
        matches = [_name_match(c, [str(grouped_by)]) for c in value]
        if "exact" in matches:
            return CONSISTENT, ""
        if "loose" in matches:
            return UNVERIFIABLE, f"the declared grouping {value} only loosely matches {grouped_by!r}"
        return CONTRADICTED, f"declared grouping {value}, but the source step's test was grouped by {grouped_by!r}"
    if not value:
        return CONSISTENT, ""
    if all(_name_match(c, columns) == "none" for c in value):
        return CONTRADICTED, f"declared grouping {value}, but the source step's test was not grouped and received {columns}"
    return UNVERIFIABLE, "the declared grouping columns are among the test's columns, which the call does not label as groups"


def _name_key(name: str) -> str:
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


def _name_match(declared: str, actual: list[str]) -> str:
    """``exact``: the same name up to case, spaces and underscores. ``loose``:
    one name contains the other ("satisfaction" for ``satisfaction_score``),
    which is too weak to confirm and too close to contradict. ``none``: no
    column of the call resembles it."""
    key = _name_key(declared)
    keys = [_name_key(a) for a in actual]
    if key in keys:
        return "exact"
    # The shorter name must be a real word, not a one-letter column that occurs in anything.
    if any((len(key) >= 3 and key in other) or (len(other) >= 3 and other in key) for other in keys):
        return "loose"
    return "none"


def _named_test(method: str) -> str | None:
    text = method.strip().lower().replace("_", " ")
    matches = [test for test, words in _METHOD_WORDS if any(word.replace("_", " ") in text for word in words)]
    return matches[0] if len(matches) == 1 else None


# ---- columns ---------------------------------------------------------------------------------


def _declared_columns(declared: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    for names in columns_by_field(declared).values():
        seen.extend(c for c in names if c not in seen)
    return seen


def columns_at_step(state: "AnalysisState", step: int) -> set[str]:
    """The columns of the working dataset a step ran on: the dataset as the
    run received it, with every change before that step that is still in
    effect. A change that was rolled back never reached a later step."""
    initial = state.initial_dataframe if state.initial_dataframe is not None else state.dataframe
    columns = [str(c) for c in initial.columns]
    for change in state.effective_frame_changes():
        if change["step"] < step:
            columns = list(change["columns_after"])
    return set(columns)


def _absent_everywhere(state: "AnalysisState", column: str, sources: list["Observation"]) -> bool:
    if any(column in columns_at_step(state, o.step) for o in sources):
        return False
    if _mentioned_in_text(column, sources):
        return False
    return not any(_returned(column, o) for o in sources)


def _mentioned_in_text(column: str, sources: list["Observation"]) -> bool:
    """Whether a source step's code or query writes the name as a whole word. A hint only."""
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])")
    return any(
        isinstance(o.tool_input.get(key), str) and pattern.search(o.tool_input[key])
        for o in sources
        for key in _FREE_CODE_KEYS
    )


def _returned(column: str, observation: "Observation") -> bool:
    """Whether the step's output uses the name as a column or a key."""
    data = step_output(observation)
    names = {str(c) for c in data.get("columns") or []}
    value = data.get("value")
    if isinstance(value, dict):
        names |= {str(k) for k in value}
    names |= {str(k) for k in data}
    return column in names


# ---- parsing helpers -------------------------------------------------------------------------


def _field(status: str, reason: str = "") -> dict[str, Any]:
    return {"status": status, "reasons": [reason] if reason else []}


def _names(value: Any) -> list[str] | None:
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return None
    names: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip() and item.strip() not in names:
            names.append(item.strip())
    return names


def _filters(value: Any) -> list[dict[str, Any]] | None:
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return None
    filters = []
    for item in value:
        if isinstance(item, str) and item.strip():
            filters.append({"column": None, "condition": item.strip()})
        elif isinstance(item, dict):
            column = item.get("column")
            condition = item.get("condition")
            column = column.strip() if isinstance(column, str) and column.strip() else None
            condition = str(condition).strip() if condition not in (None, "") else ""
            if column or condition:
                filters.append({"column": column, "condition": condition})
    return filters
