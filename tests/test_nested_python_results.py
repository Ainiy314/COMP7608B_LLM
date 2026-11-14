import json

import numpy as np
import pandas as pd

from tools.python_analysis import _serialize_result
from backend.api.schemas import AnalyzeResponse


def test_nested_tables_are_structured_and_json_serializable():
    frame = pd.DataFrame({"value": [1.0, np.nan]})
    result = _serialize_result({"table": frame, "nested": [{"series": frame.value}],
                                "array": np.array([1, 2]), "missing": pd.NA})
    assert result["value"]["table"] == {"kind": "dataframe", "shape": [2, 1], "value": {"value": [1.0, None]}}
    assert result["value"]["nested"][0]["series"]["kind"] == "series"
    json.dumps(result, allow_nan=False)
    # Exercise the same Pydantic JSON serialization that failed in the API.
    from pydantic import TypeAdapter
    assert json.loads(TypeAdapter(dict).dump_json(result))["value"]["array"] == [1, 2]
    assert pd.isna(frame.iloc[1, 0])
