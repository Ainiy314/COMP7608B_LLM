"""Semantic data-analysis tools.

Exactly four tools are exposed at the LLM level (see CLAUDE.md section 4):
data inspection, python analysis, statistical analysis, and visualization.
Each tool hides its underlying library (pandas/numpy/scipy/matplotlib)
behind a small, semantic parameter surface so that "tool selection" is a
meaningful decision rather than a choice between individual library calls.
"""
