"""Comparison systems (CLAUDE.md section 13).

* Baseline 1 -- LLM without external tools: :class:`baselines.no_tools.NoToolsBaseline`.
* Baseline 2 -- fixed tool-use agent: ``Agent`` with ``tool_selection_mode="fixed"``.
* Baseline 3 -- dynamic tool-use without verification: ``Agent`` with
  ``verification_enabled=False``.

Baselines 2 and 3 are configurations of the same ``Agent`` (see
``agent.core.AgentConfig``), so they share every code path except the
mechanism under study. ``evaluation/runner.py`` builds all of them, plus the
2x2 and revision-off ablations, from ``configs/experiment.json``.
"""

from baselines.no_tools import NoToolsBaseline

__all__ = ["NoToolsBaseline"]
