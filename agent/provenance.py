"""Answer provenance: which executed steps an answer rests on (RELIABILITY.md section 8).

Three different things are kept apart here and everywhere they are stored:

* **declared** source steps -- what the model said when it gave the answer.
  A statement to be checked, never evidence.
* **verified** source steps -- declared steps whose *output* really contains a
  number (or the single label) the answer states. Established by code.
* **inferred** candidate steps -- found by number matching when nothing was
  declared (an old run, a fixed-order agent). A guess, labelled as one.

Only what a step **returned** counts as a source. The code or query that was
sent to the tool, and the text of the task, are inputs: a number that only
occurs there was not computed by any step.

Pure functions over ``AnalysisState``; no LLM calls.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from agent.numbers import NumberMention, evidence_values, extract_numbers, is_supported
from agent.state import (
    OUTCOME_FAILURE,
    OUTCOME_PASS,
    OUTCOME_PASS_DISCLOSED,
    OUTCOME_UNABLE,
    OUTCOME_UNSTABLE,
    worst_outcome,
)
from tools.base import ToolStatus

if TYPE_CHECKING:
    from agent.state import AnalysisState, Observation, VerificationResult

# Parts of a tool result that repeat its input rather than report an output.
INPUT_ECHO_KEYS = frozenset({"code", "query", "check_of", "no_result"})
# Parts of a tool result that describe the computation rather than state a
# result (RELIABILITY.md 7.2): how many rows were used, whether a test's
# premises held. A number in there is not something an answer can cite.
DIAGNOSTIC_KEYS = frozenset({"premises"})

# How a number the answer states relates to the declared steps.
SUPPORTED = "supported"  # in a declared step's output, under a name the answer or task mentions
SUPPORTED_BY_VALUE = "supported_by_value"  # in a declared step's output that gives it no meaningful name
NAMED_DIFFERENTLY = "named_differently"  # in a declared step's output, but only under a name the answer never mentions
FOUND_ELSEWHERE = "found_elsewhere"  # not in a declared step's output; another step returned the same value
TASK_GIVEN = "task_given"  # quoted from the task text; not a computed result
NOT_REQUIRED = "not_required"  # small integer / conventional threshold that no step returned
UNSUPPORTED = "unsupported"  # no step returned it and the task does not state it

STATUS_VERIFIED = "verified"
STATUS_VERIFIED_INCOMPLETE = "verified_incomplete"
"""A source step was verified, but something about the answer could not be
checked (a source step's own check could not be done, or one stated number
could not be tied to the declared steps). Not the same as an unknown source."""
STATUS_UNDETERMINED = "undetermined"
"""No step could be established as the answer's source."""
STATUS_REJECTED = "rejected"
STATUS_UNSTABLE = "unstable"
STATUS_NOT_CHECKED = "not_checked"

# Words that say nothing about what a number means.
_GENERIC_NAME_TOKENS = frozenset(
    "value values result results total sum count counts mean avg average median min max number num rows row "
    "columns column shape data the and for per with from".split()
)
_TOKEN_RE = re.compile(r"[a-z]{3,}")
_MAX_LABEL_CHARS = 60
_MANN_WHITNEY = r"mann[\s_\-–—]*whitney"
_STATISTIC_LABELS = {
    "mannwhitney_u": rf"{_MANN_WHITNEY}(?:\s+u\s+test\s+(?:gives|yielded|returned))?[\s_]+u\s*[:=]\s*$",
    "mannwhitney_p": rf"{_MANN_WHITNEY}(?:\s+u\s+test\s+(?:gives|yielded|returned))?[\s_]+(?:u\s*[:=]\s*-?\d+(?:\.\d+)?\s*[,;]\s*)?p(?:[- ]value)?\s*[:=]\s*$",
    "cohens_d": r"cohen(?:['’]s|s)?[\s_]+d\s*[:=]\s*$",
}


def normalize_declared_steps(raw: Any) -> list[int] | None:
    """The model's ``source_steps`` as a list of step numbers, or ``None`` when
    it declared nothing usable. Never raises: a malformed declaration is no
    declaration."""
    if raw is None or isinstance(raw, (str, bool, dict)):
        if isinstance(raw, str) and raw.strip().isdigit():
            raw = [raw]
        else:
            return None
    if isinstance(raw, (int, float)):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return None
    steps: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number.is_integer() and number > 0 and int(number) not in steps:
            steps.append(int(number))
    return steps or None


def step_output(observation: "Observation") -> dict[str, Any]:
    """What the step returned as a result: without the echo of what was sent
    to it, and without the diagnostics about how it was computed."""
    return {k: v for k, v in observation.data.items() if k not in INPUT_ECHO_KEYS and k not in DIAGNOSTIC_KEYS}


def output_values(observation: "Observation") -> list[float]:
    """Every number in the step's output."""
    return evidence_values([json.dumps(step_output(observation), default=str)])


def output_named_numbers(observation: "Observation") -> list[tuple[list[str], float]]:
    """The numbers of the step's output, each with the name the output gives
    it: the dictionary key it sits directly under, or for a table row its text
    cells and its column name. An empty list when the output does not name it."""
    data = step_output(observation)
    if data.get("kind") == "rows" and isinstance(data.get("value"), list):
        return _row_numbers([str(c) for c in data.get("columns", [])], data["value"])
    found: list[tuple[list[str], float]] = []
    _walk(data, [], found)
    return found


def output_labels(observation: "Observation") -> set[str]:
    """The text values and labels in the step's output (lower-cased)."""
    data = step_output(observation)
    labels: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, str):
            text = value.strip().lower()
            if 1 < len(text) <= _MAX_LABEL_CHARS and not _is_number_text(text):
                labels.add(text)
        elif isinstance(value, dict):
            for key, inner in value.items():
                visit(str(key))
                visit(inner)
        elif isinstance(value, (list, tuple)):
            for inner in value:
                visit(inner)

    kind = data.get("kind")
    if kind in ("series", "dict", "scalar", "rows", "dataframe", "list", "str"):
        visit(data.get("value"))
    return labels


def infer_candidate_steps(state: "AnalysisState", answer: str) -> list[int]:
    """Steps the answer's numbers *may* come from: for each number the task
    does not state, the latest successful step whose output contains it
    (a step that only re-checks another is used when nothing else matches).
    A guess for answers that declare no source -- never a verified source."""
    task_values = evidence_values([state.task])
    candidates: list[int] = []
    for mention in extract_numbers(answer):
        if is_supported(mention, task_values):
            continue
        plain, checks = [], []
        for obs in state.observations:
            if obs.status is ToolStatus.SUCCESS and is_supported(mention, output_values(obs)):
                (checks if obs.tool_input.get("check_of") is not None else plain).append(obs.step)
        chosen = (plain or checks)[-1:] if (plain or checks) else []
        candidates.extend(step for step in chosen if step not in candidates)
    return sorted(candidates)


def trace_answer(
    state: "AnalysisState", answer: str, declared: list[int] | None, exempt: "callable[[NumberMention], bool]"
) -> dict[str, Any]:
    """Everything the provenance check establishes about one candidate answer.

    Returns a JSON-serializable record with the declared, verified and inferred
    steps kept apart, the source chain, how each stated number relates to the
    declared steps, the ``outcome`` (one of the five check outcomes), a
    ``status`` for display and the ``reasons`` behind the outcome."""
    record: dict[str, Any] = {
        "declared_source_steps": list(declared) if declared else None,
        "verified_source_steps": [],
        "inferred_source_steps": [],
        "source_chain": [],
        "numbers": [],
        "matched_label": None,
        "chain_issues": [],
        "disclosed_steps": [],
        "unchecked_upstream_steps": [],
        "notes": [],
        "outcome": OUTCOME_UNABLE,
        "status": STATUS_UNDETERMINED,
        "reasons": [],
    }

    if not declared:
        record["inferred_source_steps"] = infer_candidate_steps(state, answer)
        guess = (
            f" Number matching suggests step(s) {record['inferred_source_steps']}; that is a guess, not a verified source."
            if record["inferred_source_steps"]
            else ""
        )
        record["reasons"].append("the answer declares no source steps, so its source could not be determined." + guess)
        return record

    by_step = {obs.step: obs for obs in state.observations}
    missing = [s for s in declared if s not in by_step]
    errored = [s for s in declared if s in by_step and by_step[s].status is not ToolStatus.SUCCESS]
    if missing or errored:
        if missing:
            record["reasons"].append(f"declared source step(s) {missing} do not exist in this run")
        if errored:
            record["reasons"].append(f"declared source step(s) {errored} raised an error and returned no result")
        return _finish(record, OUTCOME_FAILURE)

    declared_observations = [by_step[s] for s in declared]
    other_observations = [o for o in state.observations if o.status is ToolStatus.SUCCESS and o.step not in declared]
    task_values = evidence_values([state.task])
    context = f"{answer}\n{state.task}".lower()

    verified: list[int] = []
    for mention in extract_numbers(answer):
        prefix = answer[max(0, mention.start - 120):mention.start].lower()
        entry = _classify(mention, declared_observations, other_observations, task_values, context, prefix, exempt(mention))
        record["numbers"].append(entry)
        if entry["status"] in (SUPPORTED, SUPPORTED_BY_VALUE):
            verified.extend(s for s in entry["steps"] if s not in verified)

    conflicts = [n for n in record["numbers"] if n["status"] == FOUND_ELSEWHERE]
    unsupported = [n for n in record["numbers"] if n["status"] == UNSUPPORTED]
    renamed = [n for n in record["numbers"] if n["status"] == NAMED_DIFFERENTLY]
    if conflicts:
        listed = "; ".join(f"{n['text']} (returned by step(s) {n['elsewhere_steps']})" for n in conflicts)
        record["reasons"].append(
            f"source conflict: the declared step(s) {declared} did not return {listed}. "
            "Check which step supports each number and declare it."
        )
    if conflicts:
        record["verified_source_steps"] = sorted(verified)
        return _finish(record, OUTCOME_FAILURE)
    if unsupported:
        # No step returned these at all. Rejecting that is the grounding check's job;
        # here they are only recorded and can never count as verified.
        record["reasons"].append(
            f"no step returned {[n['text'] for n in unsupported]}; a number in code or in the task text is not a computed result"
        )

    if not verified and not renamed:
        label_step, label = _single_label_match(answer, declared_observations)
        if label_step is not None:
            verified.append(label_step)
            record["matched_label"] = {"step": label_step, "label": label}

    record["verified_source_steps"] = sorted(verified)
    outcomes = [OUTCOME_UNABLE] if unsupported else [OUTCOME_PASS]
    if renamed:
        listed = "; ".join(f"{n['text']} appears as {n['names']}" for n in renamed)
        record["reasons"].append(
            f"the declared step(s) returned the value(s) under a name the answer does not mention ({listed}); "
            "an equal number alone does not show that the step supports this conclusion"
        )
        outcomes.append(OUTCOME_UNABLE)
    if not verified:
        record["reasons"].append(
            f"nothing the answer states could be tied to the output of the declared step(s) {declared}"
        )
        outcomes.append(OUTCOME_UNABLE)

    if verified:
        chain = source_chain(state, verified)
        record["source_chain"] = chain
        for issue in chain_issues(state, verified, chain):
            if issue["outcome"] == OUTCOME_UNABLE and issue["kind"] == "step_check" and issue["step"] not in verified:
                # An upstream step with no result of its own to check (a cleaning
                # snippet that returns None). That is a fact about that step, not
                # about the answer: no check looks at what any cleaning step did to
                # the data, whether it returns a value or not. Recorded, not counted.
                record["unchecked_upstream_steps"].append(issue["step"])
                record["notes"].append(issue["reason"])
                continue
            if issue["outcome"] == OUTCOME_PASS_DISCLOSED:
                record["disclosed_steps"].append(issue["step"])
            else:
                record["chain_issues"].append(issue)
                record["reasons"].append(issue["reason"])
            outcomes.append(issue["outcome"])

    return _finish(record, worst_outcome(outcomes))


def source_chain(state: "AnalysisState", sources: list[int]) -> list[int]:
    """The verified source steps plus every earlier step whose change to the
    working dataset is still in effect (a change that was rolled back is not
    part of what the sources read)."""
    if not sources:
        return []
    last = max(sources)
    upstream = {c["step"] for c in state.working_frame_changes if not c.get("rolled_back") and c["step"] < last}
    return sorted(set(sources) | upstream)


def chain_issues(state: "AnalysisState", sources: list[int], chain: list[int]) -> list[dict[str, Any]]:
    """What stands against the chain: a step whose own check did not pass, and a
    cross-check that disagrees with a source step and was never resolved.
    Steps outside the chain are not looked at. Every chain step whose check is
    not a plain pass is listed; ``trace_answer`` decides which of them count
    (an upstream step that merely could not be checked does not)."""
    checks = _step_checks(state)
    issues: list[dict[str, Any]] = []
    for step in chain:
        check = checks.get(step)
        if check is None or check.outcome == OUTCOME_PASS:
            continue
        role = "source step" if step in sources else "upstream step that changed the data"
        wording = {
            OUTCOME_FAILURE: "failed its check",
            OUTCOME_UNSTABLE: "is unstable",
            OUTCOME_UNABLE: "could not be checked",
            OUTCOME_PASS_DISCLOSED: "passed with a stated choice",
        }[check.outcome]
        issues.append(
            {"step": step, "outcome": check.outcome, "kind": "step_check", "reason": f"{role} {step} {wording} ({check.reason})"}
        )

    for source in sources:
        open_dispute = None
        for obs in state.observations:
            if obs.step <= source or _as_int(obs.tool_input.get("check_of")) != source:
                continue
            check = checks.get(obs.step)
            if check is None:
                continue
            if _cross_check_failed(check):
                open_dispute = obs.step
            elif _cross_check_passed(check):
                open_dispute = None
        if open_dispute is not None:
            issues.append(
                {
                    "step": source,
                    "outcome": OUTCOME_FAILURE,
                    "kind": "cross_check_dispute",
                    "reason": (
                        f"the cross-check at step {open_dispute} disagrees with source step {source} "
                        "and no later cross-check of that step agreed"
                    ),
                }
            )
    return issues


# ---- internals ------------------------------------------------------------------------------------


def _finish(record: dict[str, Any], outcome: str) -> dict[str, Any]:
    record["outcome"] = outcome
    if outcome == OUTCOME_UNABLE:
        # "Undetermined" is only for an answer with no established source at all.
        record["status"] = STATUS_VERIFIED_INCOMPLETE if record["verified_source_steps"] else STATUS_UNDETERMINED
    else:
        record["status"] = {OUTCOME_FAILURE: STATUS_REJECTED, OUTCOME_UNSTABLE: STATUS_UNSTABLE}.get(outcome, STATUS_VERIFIED)
    return record


def _classify(
    mention: NumberMention,
    declared: list["Observation"],
    others: list["Observation"],
    task_values: list[float],
    context: str,
    prefix: str,
    is_exempt: bool,
) -> dict[str, Any]:
    entry: dict[str, Any] = {"text": mention.text, "status": UNSUPPORTED, "steps": [], "names": [], "elsewhere_steps": []}
    linked_steps, value_only_steps, renamed_steps, renamed_names = [], [], [], []
    for obs in declared:
        if not is_supported(mention, output_values(obs)):
            continue
        # Each place the value occurs in this step's output, with the meaningful names it carries there.
        occurrences = [
            [n for n in names if _name_tokens(n)]
            for names, value in output_named_numbers(obs)
            if is_supported(mention, [value])
        ]
        linked = [n for names in occurrences for n in names if _mentioned(n, context, prefix)]
        if linked:
            linked_steps.append(obs.step)
            entry["names"].extend(n for n in linked if n not in entry["names"])
        elif not occurrences or any(not names for names in occurrences):
            value_only_steps.append(obs.step)  # somewhere the output gives the value no meaningful name
        else:
            renamed_steps.append(obs.step)
            renamed_names.extend(n for names in occurrences for n in names if n not in renamed_names)

    if linked_steps:
        entry.update(status=SUPPORTED, steps=linked_steps + value_only_steps)
    elif value_only_steps:
        entry.update(status=SUPPORTED_BY_VALUE, steps=value_only_steps)
    elif renamed_steps:
        entry.update(status=NAMED_DIFFERENTLY, steps=renamed_steps, names=renamed_names)
    elif is_supported(mention, task_values):
        entry["status"] = TASK_GIVEN
    else:
        elsewhere = [o.step for o in others if is_supported(mention, output_values(o))]
        if is_exempt:
            entry["status"] = NOT_REQUIRED
        elif elsewhere:
            entry.update(status=FOUND_ELSEWHERE, elsewhere_steps=elsewhere)
    return entry


def _single_label_match(answer: str, declared: list["Observation"]) -> tuple[int | None, str | None]:
    """A text conclusion is tied to a step only when that step returned exactly
    one label and the answer contains it. A step that lists several labels
    (all regions, say) does not show which one the conclusion should name."""
    text = answer.lower()
    for obs in declared:
        labels = output_labels(obs)
        if len(labels) == 1:
            label = next(iter(labels))
            if re.search(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])", text):
                return obs.step, label
    return None, None


def _step_checks(state: "AnalysisState") -> dict[int, "VerificationResult"]:
    return {v.step: v for v in state.verifications if v.scope == "step"}  # the latest check of a step wins


def _cross_check_failed(check: "VerificationResult") -> bool:
    if check.issues:
        return any(i["method"] == "cross_check" and i["outcome"] == OUTCOME_FAILURE for i in check.issues)
    return check.method == "cross_check" and check.outcome == OUTCOME_FAILURE


def _cross_check_passed(check: "VerificationResult") -> bool:
    return check.passed and "cross_check" in check.method.split("+")


def _walk(value: Any, names: list[str], found: list[tuple[list[str], float]]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        found.append((list(names), float(value)))
    elif isinstance(value, dict):
        for key, inner in value.items():
            if key in ("kind", "truncated"):
                continue
            # A number is named by the key it sits under. Keys further out are
            # containers ("quality_issues", "describe"), not the number's meaning.
            _walk(inner, names if key == "value" else [str(key)], found)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            _walk(inner, names, found)


def _row_numbers(columns: list[str], rows: list[Any]) -> list[tuple[list[str], float]]:
    found: list[tuple[list[str], float]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != len(columns):
            continue
        labels = [str(cell) for cell in row if isinstance(cell, str)]
        for column, cell in zip(columns, row):
            if isinstance(cell, (int, float)) and not isinstance(cell, bool):
                found.append((labels + [column], float(cell)))
    return found


def _name_tokens(name: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(name.lower()) if t not in _GENERIC_NAME_TOKENS}


def _mentioned(name: str, context: str, prefix: str) -> bool:
    """Whether the answer or the task uses a word of this name (compared on the
    first six letters, so 'percentage' matches 'percent')."""
    statistic_label = _STATISTIC_LABELS.get(name.lower())
    if statistic_label:
        return re.search(rf"\b{statistic_label}", prefix) is not None
    return any(token[:6] in context for token in _name_tokens(name))


def _is_number_text(text: str) -> bool:
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
