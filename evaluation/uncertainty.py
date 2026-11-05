"""Bootstrap confidence intervals, resampling *tasks*.

Repeats of one task are not independent evidence: the same task is easy or
hard for every repeat. So repeats are first averaged within a task and the
task is the unit that is resampled. Comparisons are paired: both systems must
have a value on a task for it to count."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable

import numpy as np

N_RESAMPLES = 10_000
LEVEL = 0.95


def task_means(runs: Iterable[Any], value: Callable[[Any], float | None]) -> dict[str, float]:
    """Mean of ``value`` per task; runs where it is ``None`` are left out."""
    groups: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        result = value(run)
        if result is not None:
            groups[run.task_id].append(float(result))
    return {task: sum(values) / len(values) for task, values in groups.items()}


def bootstrap_ci(values: Iterable[float], seed: int = 0) -> dict[str, Any]:
    data = np.asarray(list(values), dtype=float)
    if data.size == 0:
        return {"mean": None, "low": None, "high": None, "n_tasks": 0}
    picks = np.random.default_rng(seed).integers(0, data.size, size=(N_RESAMPLES, data.size))
    low, high = np.quantile(data[picks].mean(axis=1), [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return {"mean": float(data.mean()), "low": float(low), "high": float(high), "n_tasks": int(data.size)}


def task_ci(runs: Iterable[Any], value: Callable[[Any], float | None]) -> dict[str, Any]:
    return bootstrap_ci(task_means(runs, value).values())


def paired_difference(
    runs: Iterable[Any], baseline: str, treatment: str, value: Callable[[Any], float | None]
) -> dict[str, Any]:
    """``treatment`` minus ``baseline`` over the tasks both have a value on."""
    runs = list(runs)
    before = task_means((r for r in runs if r.system == baseline), value)
    after = task_means((r for r in runs if r.system == treatment), value)
    shared = sorted(before.keys() & after.keys())
    result = bootstrap_ci(after[task] - before[task] for task in shared)
    result["excludes_zero"] = None if not shared else bool(result["low"] > 0 or result["high"] < 0)
    return result
