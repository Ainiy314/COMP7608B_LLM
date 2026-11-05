"""Baseline 1 -- LLM without external tools (CLAUDE.md section 13).

The model sees a preview of the table and answers from its own reasoning;
it cannot run code or any analysis tool. It returns an ``AnalysisState`` so
the evaluation code can treat every system's run the same way (final answer,
answer attempts, LLM cost), with empty tool/observation lists.
"""

from __future__ import annotations

import pandas as pd

from agent.events import EventType
from agent.llm import LLMInterface
from agent.state import AnalysisState

# DECISION[D5]: how much of the table Baseline 1 gets to see. Too little makes
# the baseline a strawman (it cannot possibly compute a total); the whole
# table makes it competitive on small datasets. Record the chosen value when
# reporting results.
DEFAULT_MAX_ROWS = 20

_SYSTEM_PROMPT = (
    "You are a data analyst answering a question about a table WITHOUT running any code or tools. "
    "Use only the table preview provided and your own reasoning. "
    "Give a concise final answer that states the specific values or conclusions asked for. "
    'End with one line "FINAL_ANSWER: <value>" holding only what the question asks for.'
)


class NoToolsBaseline:
    def __init__(self, llm: LLMInterface, max_rows: int = DEFAULT_MAX_ROWS) -> None:
        self.llm = llm
        self.max_rows = max_rows

    def run(self, task: str, dataframe: pd.DataFrame, dataset_info: dict | None = None) -> AnalysisState:
        usage_before = self.llm.usage.snapshot()
        state = AnalysisState(
            task=task,
            dataframe=dataframe,
            dataset_info=dataset_info
            or {"n_rows": len(dataframe), "n_columns": len(dataframe.columns), "columns": {c: str(t) for c, t in dataframe.dtypes.items()}},
        )
        state.current_objective = task
        state.add_event(EventType.TASK_STARTED, reason=task)
        state.next_step()

        answer = self.llm.complete(_SYSTEM_PROMPT, self._prompt(task, dataframe))

        state.record_answer_attempt(answer, verified=None)
        state.final_answer = answer
        state.add_event(EventType.FINAL_RESULT, reason=answer)
        state.llm_usage = self.llm.usage.delta(usage_before).to_dict()
        return state

    def _prompt(self, task: str, dataframe: pd.DataFrame) -> str:
        shown = min(self.max_rows, len(dataframe))
        columns = ", ".join(f"{c} ({t})" for c, t in dataframe.dtypes.items())
        return (
            f"Question: {task}\n"
            f"Columns: {columns}\n"
            f"The table has {len(dataframe)} rows; the first {shown} are shown as CSV:\n\n"
            f"{dataframe.head(shown).to_csv(index=False, lineterminator=chr(10))}"
        )
