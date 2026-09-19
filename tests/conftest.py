from __future__ import annotations

import os

import pandas as pd
import pytest

from agent.state import AnalysisState

_SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.read_csv(_SAMPLE_CSV)


@pytest.fixture
def sample_state(sample_df: pd.DataFrame) -> AnalysisState:
    return AnalysisState(task="test task", dataframe=sample_df)
