"""``LLM_PROVIDER=demo``: a deterministic stand-in for the model, for trying out the UI.

Everything except the model's *decisions* is the real system: the tools run on
the real dataset, verification and revision run, the state is updated, and the
backend builds the trajectory the page shows. Only "which tool next, with what
arguments" comes from the fixed rules below instead of DeepSeek.

The rules read the rendered analysis state in the prompt (like the real model)
and decide from it, so the trajectory reacts to what the tools returned:

    nothing done          -> data_inspection
    inspected             -> python_analysis (mean satisfaction per department)
    computed              -> statistical_analysis with a WRONG column name first
                             (a real tool error, so the UI shows a failure + revision)
    that call failed      -> statistical_analysis again, corrected
    tested                -> visualization (box plot)
    plotted               -> final answer quoting the numbers from the t-test result

It is written for the bundled sample dataset (``department``, ``satisfaction``)
and ignores the wording of the task. It is not an evaluation baseline.
"""

from __future__ import annotations

import json
import re

from agent.llm import LLMInterface

_TOOLS = ["data_inspection", "python_analysis", "sql_analysis", "statistical_analysis", "visualization"]
_ACTION_RE = re.compile(r"\s+\[step (\d+)\] (\w+)\(.*\) -> (success|error)(?: \| verification: (PASS_DISCLOSED|PASS|UNABLE_TO_CHECK|UNSTABLE|FAIL))?$")

_MEANS_CODE = "result = df.groupby('department')['satisfaction'].mean().round(3)"


class DemoLLM(LLMInterface):
    def complete(self, system: str, user: str) -> str:
        self.usage.record(latency_ms=0.0)
        if "task-understanding component" in system:
            question = re.search(r"Question: (.*)", user).group(1)
            return json.dumps(
                {
                    "objective": f"[demo mode] {question}",
                    "expected_output": "group means, a Welch t-test p-value, and a plot",
                    "candidate_operations": ["data inspection", "group means", "hypothesis test", "plot"],
                    "ambiguities": [],
                }
            )
        if "tool-selection component" in system:
            return json.dumps(self._decide(user))
        return "Demo mode: no analysis could be completed within the step budget."  # best-effort answer fallback

    def _decide(self, prompt: str) -> dict:
        actions = _parse_actions(prompt)
        last = actions[-1] if actions else None
        interpretation = f"Last result: {last['result'][:100]}" if last else ""
        ok = {a["tool"] for a in actions if a["status"] == "success"}
        tried_stats = any(a["tool"] == "statistical_analysis" for a in actions)

        if last is None:
            return self._call("data_inspection", {"aspect": "quality"}, "check the data before analysing it",
                              "nothing has been looked at yet", interpretation)
        if "python_analysis" not in ok and "data_inspection" in ok:
            return self._call("python_analysis", {"code": _MEANS_CODE}, "compare satisfaction across departments",
                              "a group mean is a plain aggregation", interpretation)
        if "statistical_analysis" not in ok and not tried_stats:
            return self._call(
                "statistical_analysis",
                {"test": "ttest_ind", "columns": ["satisfaction_score"], "group_by": "department", "groups": ["Electronics", "Grocery"]},
                "test whether the difference is statistically significant",
                "asking whether the group means differ calls for a hypothesis test (demo: this first call uses a wrong column name)",
                interpretation,
            )
        if "statistical_analysis" not in ok:
            return self._call(
                "statistical_analysis",
                {"test": "ttest_ind", "columns": ["satisfaction"], "group_by": "department", "groups": ["Electronics", "Grocery"]},
                "repeat the t-test with the correct column",
                "the previous call failed on an unknown column; retry with the real column name",
                interpretation,
            )
        if "visualization" not in ok:
            return self._call("visualization", {"kind": "box", "x": "satisfaction", "group_by": "department"},
                              "plot the distributions behind the test", "a box plot shows the spread the t-test summarises", interpretation)
        return self._final_answer(actions, interpretation)

    def _final_answer(self, actions: list[dict], interpretation: str) -> dict:
        source = next(a for a in reversed(actions) if a["tool"] == "statistical_analysis" and a["status"] == "success")
        stats = source["result"]
        values = dict(re.findall(r"(\w+)=([-\d.e]+)", stats))
        p = float(values["p_value"])
        verdict = "statistically significant" if p < 0.05 else "not statistically significant"
        text = (
            f"Electronics vs Grocery satisfaction: mean {values['mean_a']} vs {values['mean_b']} "
            f"(n = {values['n_a']} and {values['n_b']}). Welch t-test p = {values['p_value']}, "
            f"so the difference is {verdict} at the conventional 0.05 level."
        )
        return {
            "action": "final_answer",
            "final_answer": text,
            "source_steps": [source["step"]],  # every number in the answer is read from this step's result
            "analysis": {"measure_columns": ["satisfaction"], "group_by": ["department"], "method": "ttest_ind"},
            "reason": "the test result and the plot are available",
            "interpretation": interpretation,
        }

    def _call(self, tool: str, arguments: dict, objective: str, reason: str, interpretation: str) -> dict:
        return {
            "interpretation": interpretation,
            "next_objective": objective,
            "action": "call_tool",
            "selected_tool": tool,
            "arguments": arguments,
            "confidence": 0.9,
            "reason": f"[demo] {reason}",
            "candidates": [
                {
                    "tool": name,
                    "relevance": 0.95 if name == tool else 0.2,
                    "expected_reliability": 0.9,
                    "estimated_cost": 0.3,
                    "rationale": "chosen by the demo rules" if name == tool else "not chosen by the demo rules at this point",
                }
                for name in _TOOLS
            ],
        }


def _parse_actions(prompt: str) -> list[dict]:
    lines = prompt.splitlines()
    actions = []
    for index, line in enumerate(lines):
        match = _ACTION_RE.match(line)
        if match:
            result = next((l.split("result:", 1)[1].strip() for l in lines[index + 1 : index + 6] if "result:" in l), "")
            actions.append(
                {"step": int(match[1]), "tool": match[2], "status": match[3], "verification": match[4], "result": result}
            )
    return actions
