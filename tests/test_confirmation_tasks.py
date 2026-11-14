import json

import pandas as pd

from scripts.build_confirmation_tasks import build
from evaluation.tasks import load_tasks


def test_new_task_oracles_recomputed_independently(tmp_path):
    build(tmp_path)
    tasks = load_tasks(tmp_path / "data/confirmation_v1/tasks.json", root=tmp_path)
    assert len(tasks) == 20
    assert sum("chart" in t.required_capabilities for t in tasks) == 4
    for task in tasks:
        frame = pd.read_csv(task.dataset_path(tmp_path))
        stratum = task.metadata["stratum"]
        if stratum == "clean_chart":
            assert len(frame) == task.ground_truth.expect["n"]
            continue
        if stratum == "duplicates":
            frame = frame.drop_duplicates()
        values = pd.to_numeric(frame.reading, errors="coerce")
        if stratum == "explicit_range":
            values = values[values.between(0, 100)]
        assert abs(values.mean() - task.ground_truth.value) < 1e-10
        if stratum == "legal_extreme":
            assert values.max() > 50000 - 1
            assert values.mean() > 1000
    before = (tmp_path / "data/confirmation_v1/manifest.json").read_bytes()
    build(tmp_path)
    assert before == (tmp_path / "data/confirmation_v1/manifest.json").read_bytes()
