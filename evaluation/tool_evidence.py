"""What a run's record shows about tool use, beyond which names were chosen.

``valid_tools`` cannot separate the fixed baseline from dynamic selection (its
two tools are valid on every task), so tool selection is judged from evidence:

* **capabilities** -- did the run actually do what the task needs: produce a
  chart, run a statistical test?
* **strategy events** -- after a setback (tool error, or a step check that
  failed or was unstable), what did the run try next, and did that work?
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from tools.base import ToolStatus

if TYPE_CHECKING:
    from agent.state import AnalysisState, Observation

CAPABILITY_CHART = "chart"
CAPABILITY_STATISTICAL_TEST = "statistical_test"

_TEST_CODE_RE = re.compile(r"\b(?:stats|scipy)\.|\.corr\(")
"""A text match on free code: it can be fooled by a comment, so it only ever
credits Python with a test, and the statistical tool is the structured route."""


def _succeeded(observation: "Observation") -> bool:
    return observation.status == ToolStatus.SUCCESS


def capabilities_demonstrated(observations: list["Observation"]) -> set[str]:
    shown: set[str] = set()
    for observation in observations:
        if not _succeeded(observation):
            continue
        if observation.tool_name == "visualization" and observation.artifacts:
            shown.add(CAPABILITY_CHART)
        elif observation.tool_name == "statistical_analysis":
            shown.add(CAPABILITY_STATISTICAL_TEST)
        elif observation.tool_name == "python_analysis" and _TEST_CODE_RE.search(str(observation.tool_input.get("code", ""))):
            shown.add(CAPABILITY_STATISTICAL_TEST)
    return shown


def strategy_events(state: "AnalysisState") -> list[dict[str, Any]]:
    """One entry per setback: what happened and what the next tool call did.
    ``switched`` and ``next_ok`` are ``None`` when nothing followed."""
    flagged = {v.step for v in state.verifications if v.scope == "step" and v.blocks_answer}
    observations = sorted(state.observations, key=lambda o: o.step)

    def clean(observation: "Observation") -> bool:
        return _succeeded(observation) and observation.step not in flagged

    events = []
    for index, observation in enumerate(observations):
        if clean(observation):
            continue
        following = observations[index + 1] if index + 1 < len(observations) else None
        events.append(
            {
                "step": observation.step,
                "kind": "tool_error" if not _succeeded(observation) else "check",
                "tool": observation.tool_name,
                "next_tool": following.tool_name if following else None,
                "switched": following.tool_name != observation.tool_name if following else None,
                "next_ok": clean(following) if following else None,
            }
        )
    return events
