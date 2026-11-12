from __future__ import annotations

import os

import pandas as pd
import pytest

from agent.state import AnalysisState

_SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")


@pytest.fixture(autouse=True, scope="session")
def _runs_in_temp_dir(tmp_path_factory):
    """Runs are saved to disk (``evaluation/run_store.py``); tests must not
    write into the real ``outputs/runs``."""
    previous = os.environ.get("RUNS_DIR")
    os.environ["RUNS_DIR"] = str(tmp_path_factory.mktemp("runs"))
    yield
    if previous is None:
        os.environ.pop("RUNS_DIR", None)
    else:
        os.environ["RUNS_DIR"] = previous


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.read_csv(_SAMPLE_CSV)


@pytest.fixture
def sample_state(sample_df: pd.DataFrame) -> AnalysisState:
    return AnalysisState(task="test task", dataframe=sample_df)


@pytest.fixture(autouse=True, scope="session")
def _web_api_on_the_formal_v2_config():
    """The API tests were written against the formal-v2 systems
    (``configs/experiment.json``) and keep testing them; the web UI's own
    default is the round-4 config (``backend/api/service.py``), tested in
    ``tests/test_verification_tool.py``."""
    previous = os.environ.get("EXPERIMENT_CONFIG")
    os.environ["EXPERIMENT_CONFIG"] = os.path.join(os.path.dirname(__file__), "..", "configs", "experiment.json")
    yield
    if previous is None:
        os.environ.pop("EXPERIMENT_CONFIG", None)
    else:
        os.environ["EXPERIMENT_CONFIG"] = previous
