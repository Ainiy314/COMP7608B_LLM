"""SQL Analysis Tool.

Semantic responsibility: relational queries over the working dataset --
aggregation, grouping, filtering and ranking written as SQL. Its main job in
this project is the *independent* computation path: the same quantity can be
computed by ``python_analysis`` and by a SQL query, and the verifier compares
the two (see ``agent/verifier.py::CrossCheckStrategy``).

The dataset is loaded into an in-memory SQLite database for each call, as the
table ``data`` (one column per dataset column). Nothing is written back, and
only one read-only ``SELECT`` (or ``WITH ... SELECT``) statement is accepted.
"""

from __future__ import annotations

import sqlite3
from typing import Any, TYPE_CHECKING

from tools.base import Tool, ToolResult, ToolStatus, format_number, truncate

if TYPE_CHECKING:
    from agent.state import AnalysisState

TABLE_NAME = "data"
"""The working dataset is always queried as this table."""


def read_only_error(query: str) -> str | None:
    """Why a query may not run, or ``None`` if it is one read-only statement.

    A ``;`` inside a string literal is also rejected; that is a deliberate
    simplification. ``PRAGMA query_only`` is the second line of defence."""
    text = query.strip().rstrip(";").strip()
    if ";" in text:
        return "only one SQL statement is allowed"
    if not text.lower().startswith(("select", "with")):
        return "only read-only SELECT queries (or WITH ... SELECT) are allowed"
    return None


class SQLAnalysisTool(Tool):
    name = "sql_analysis"
    description = (
        "Run one read-only SQL SELECT over the working dataset, which is the table "
        f"'{TABLE_NAME}' (its columns are the dataset's columns). Use it for aggregation, "
        "grouping, filtering, ranking, or to compute a quantity a second way as an "
        "independent check of a python_analysis result. To check an earlier result, set "
        "'check_of' to that result's step number: the numbers of the two results are compared "
        "automatically (by name where both results name them, e.g. a group label or a column "
        "name; otherwise by value). SQL is strict about types: text in a numeric column needs an explicit "
        "CAST, and CAST('unknown' AS REAL) silently becomes 0. SQLite has no statistical functions "
        "(no t-test, no p-values, no CDFs): use it for sums, counts, means, grouping and ranking, "
        "and use statistical_analysis for tests."
    )
    capabilities = ["aggregation", "grouping", "filtering", "ranking", "independent_computation"]
    required_arguments = ["query"]
    output_description = (
        "A single value for a 1x1 result; otherwise the result rows (capped), with the column names."
    )
    estimated_cost = 0.2
    expected_reliability = 0.9

    MAX_ROWS = 1000
    """Rows returned to the agent; a longer result is cut and marked as truncated."""

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": (
                    f"One read-only SQL SELECT over the table '{TABLE_NAME}'. "
                    "Example: \"SELECT region, AVG(delivery_days) AS mean FROM data GROUP BY region\""
                ),
            },
            "check_of": {
                "type": "integer",
                "description": (
                    "Optional. The step number of an earlier result this query should reproduce "
                    "(one number, or a table with the same group labels or column names). The "
                    "verifier compares the numbers."
                ),
            },
        }

    def run(self, state: "AnalysisState", query: str = "", check_of: int | None = None, **_: Any) -> ToolResult:
        if not query or not query.strip():
            return self._error("no query provided")
        problem = read_only_error(query)
        if problem:
            return self._error(problem)

        connection = sqlite3.connect(":memory:")
        try:
            state.dataframe.to_sql(TABLE_NAME, connection, index=False)
            connection.execute("PRAGMA query_only = ON")
            cursor = connection.execute(query)
            columns = [column[0] for column in cursor.description or []]
            rows = cursor.fetchmany(self.MAX_ROWS + 1)
        except sqlite3.Error as exc:
            return self._error(f"SQL error: {exc}")
        finally:
            connection.close()

        truncated = len(rows) > self.MAX_ROWS
        rows = rows[: self.MAX_ROWS]
        if len(rows) == 1 and len(columns) == 1:
            data: dict[str, Any] = {"kind": "scalar", "value": _clean(rows[0][0])}
            summary = f"SQL returned a single value: {format_number(data['value'])}"
        else:
            data = {
                "kind": "rows",
                "columns": columns,
                "value": [[_clean(v) for v in row] for row in rows],
                "shape": [len(rows), len(columns)],
                "truncated": truncated,
            }
            summary = f"SQL returned {len(rows)} row(s) x {len(columns)} column(s)" + (" (truncated)" if truncated else "")
        data["query"] = query
        if check_of is not None:
            data["check_of"] = check_of
        return ToolResult(tool_name=self.name, status=ToolStatus.SUCCESS, summary=summary, data=data)

    def describe_result(self, data: dict[str, Any], max_chars: int) -> str:
        if data.get("kind") == "scalar":
            text = f"scalar = {format_number(data.get('value'))}" if isinstance(data.get("value"), (int, float)) else f"scalar = {data.get('value')}"
        else:
            columns = data.get("columns", [])
            rows = data.get("value", [])
            text = f"rows {data.get('shape', [0, 0])[0]} x {len(columns)}; columns={columns}; first rows: {rows[:5]}"
            if data.get("truncated"):
                text += f" (result truncated at {self.MAX_ROWS} rows)"
        return truncate(text, max_chars)


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return None if value != value or value in (float("inf"), float("-inf")) else value
    return value
