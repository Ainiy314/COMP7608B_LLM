"""Benchmark execution, metrics, and trajectory analysis (CLAUDE.md section 14).

* ``tasks``   -- task schema and loader for ``data/tasks.json``.
* ``scoring`` -- judge an answer against a task's ground truth.
* ``metrics`` -- Task Success, Result Accuracy, Recovery, Tool Selection
  Appropriateness, Efficiency, Verification Effectiveness.
* ``runner``  -- run every system in ``configs/experiment.json`` on every task.

The experimental-design choices these modules leave open are listed in
``DECISIONS.md``.
"""
