"""A test double for the LLM whose decisions are a function of the prompt.

A scripted ``MockLLM`` replays canned answers by call index, so it cannot show
that the agent's behaviour depends on what the tools returned. This double
instead *reads the state rendering in the prompt* (``agent/state_view.py``)
and decides from it, like a small analyst would:

* nothing done yet                      -> inspect the data;
* the last action errored               -> recompute with python_analysis;
* the last action failed verification  -> recompute, handling the problem the
                                           check named (drop duplicates);
* a computation passed verification    -> answer with the number *read from
                                           that result in the prompt*;
* otherwise                             -> compute. ``careful`` reads the data-
                                           quality findings and cleans up front;
                                           the sloppy variant ignores them until
                                           an error or a failed check says otherwise.

Same prompt in, same decision out: the trajectory it produces can only come
from information that reached the prompt. The python snippets it writes are
keyed on the *wording of the question* (a stand-in for an LLM's own code
writing); nothing here or in the production code knows a task id.
"""

from __future__ import annotations

import json
import re

from agent.llm import LLMInterface

_TOOLS = ["data_inspection", "python_analysis", "sql_analysis", "statistical_analysis", "visualization"]
_COMPUTE_TOOLS = {"python_analysis", "statistical_analysis"}

_CLEAN = (
    "d = df.drop_duplicates()\n"
    "d = d.assign(s=pd.to_numeric(d['sales'], errors='coerce'))\n"
    "d = d[d['s'].notna() & (d['s'] <= 10000)]\n"
)
_NAIVE = (
    "d = df.assign(s=pd.to_numeric(df['sales'], errors='coerce'))\n"
    "d = d[d['s'].notna()]\n"
)
_BODIES = {
    "ttest": (
        "a = d.loc[d['department'] == 'Electronics', 's']\n"
        "b = d.loc[d['department'] == 'Clothing', 's']\n"
        "result = round(float(stats.ttest_ind(a, b, equal_var=False).pvalue), 6)"
    ),
    "west_total": "result = round(float(d.loc[d['region'] == 'West', 's'].sum()), 2)",
    "fall": (
        "m = d.groupby(pd.to_datetime(d['date']).dt.month)['s'].sum()\n"
        "result = round(float((m[1] - m[6]) / m[1] * 100), 4)"
    ),
    "mean": "result = round(float(d['s'].mean()), 4)",
}


def _kind(question: str) -> str:
    if "Welch" in question:
        return "ttest"
    if "West region" in question:
        return "west_total"
    if "fall" in question:
        return "fall"
    return "mean"


class ReactiveLLM(LLMInterface):
    def __init__(self, careful: bool) -> None:
        self.careful = careful
        self.selection_prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.usage.record(latency_ms=0.0)
        if "task-understanding component" in system:
            question = re.search(r"Question: (.*)", user).group(1)
            return json.dumps(
                {"objective": question, "expected_output": "a single number or name", "candidate_operations": [], "ambiguities": []}
            )
        if "tool-selection component" in system:
            self.selection_prompts.append(user)
            return json.dumps(self._decide(user))
        raise AssertionError(f"unexpected LLM call: {system[:60]!r}")

    # ---- the policy: a function of the prompt only -------------------------------------

    def _decide(self, prompt: str) -> dict:
        question = re.search(r"ORIGINAL TASK: (.*)", prompt).group(1)
        actions = _parse_actions(prompt)
        findings = prompt.split("DATA-QUALITY FINDINGS", 1)[1].split("COMPLETED ACTIONS", 1)[0]

        if not actions:
            return self._call("data_inspection", {"aspect": "overview"}, "understand the data and its quality first")

        last = actions[-1]
        if last["status"] == "error":
            return self._call(
                "python_analysis",
                {"code": _code(question, clean=self.careful)},
                "compute with python_analysis instead",
                interpretation=f"the previous call failed ({last['result']})",
            )
        if last["verification"] in ("FAIL", "UNSTABLE"):  # a failed check, or a result that depends on duplicate rows
            return self._call(
                "python_analysis",
                {"code": _code(question, clean=True)},
                "recompute after handling the data problem the check reported",
                interpretation="the check failed because duplicate rows change the result",
            )

        finished = [a for a in actions if a["tool"] in _COMPUTE_TOOLS and a["status"] == "success" and a["verification"] in ("PASS", "PASS_DISCLOSED", None)]
        if finished:
            value = re.search(r"scalar = (\S+)", finished[-1]["result"]).group(1)
            return {
                "action": "final_answer",
                "final_answer": f"The answer is {value}.",
                "source_steps": [finished[-1]["step"]],  # the step the number was read from
                "analysis": {"aggregation": "other", "group_by": [], "count_unit": "rows"},
                "reason": "the verified result contains what the task asks for",
                "interpretation": f"the computation returned {value}",
            }

        if self.careful and "duplicates" in findings:
            return self._call(
                "python_analysis",
                {"code": _code(question, clean=True)},
                "compute with the data problems handled",
                interpretation="the findings list duplicates and non-numeric sales; clean before computing",
            )
        if "Welch" in question and not any(a["tool"] == "statistical_analysis" for a in actions):
            return self._call(
                "statistical_analysis",
                {"test": "ttest_ind", "columns": ["sales"], "group_by": "department", "groups": ["Electronics", "Clothing"]},
                "the task asks for a t-test",
            )
        return self._call("python_analysis", {"code": _code(question, clean=False)}, "compute the requested value")

    def _call(self, tool: str, arguments: dict, objective: str, interpretation: str = "") -> dict:
        return {
            "action": "call_tool",
            "selected_tool": tool,
            "arguments": arguments,
            "reason": objective,
            "next_objective": objective,
            "interpretation": interpretation,
            "confidence": 0.8,
            "candidates": [
                {
                    "tool": name,
                    "relevance": 0.9 if name == tool else 0.2,
                    "expected_reliability": 0.9,
                    "estimated_cost": 0.3,
                    "rationale": "best fit for the current state" if name == tool else "not the best fit now",
                }
                for name in _TOOLS
            ],
        }


def _code(question: str, clean: bool) -> str:
    return (_CLEAN if clean else _NAIVE) + _BODIES[_kind(question)]


def _parse_actions(prompt: str) -> list[dict]:
    """The completed actions as the state rendering lists them."""
    actions: list[dict] = []
    lines = prompt.splitlines()
    for index, line in enumerate(lines):
        header = re.match(r"\s+\[step (\d+)\] (\w+)\(.*\) -> (success|error)(?: \| verification: (PASS_DISCLOSED|PASS|UNABLE_TO_CHECK|UNSTABLE|FAIL))?$", line)
        if not header:
            continue
        result = next((l.split("result:", 1)[1].strip() for l in lines[index + 1 : index + 6] if "result:" in l), "")
        actions.append(
            {"step": int(header[1]), "tool": header[2], "status": header[3], "verification": header[4], "result": result}
        )
    return actions
