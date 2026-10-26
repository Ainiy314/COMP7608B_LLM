# Open decisions

Choices the code deliberately leaves to the team. Each is marked in the code
as `DECISION[Dn]` (`grep -rn "DECISION\[" .`) and has a provisional default so
the system runs. **D1** is decided (2026-10-05). **D8** has a 19-task draft that needs your review.

| ID | Decision | Where | Provisional default | Why it matters |
|----|----------|-------|---------------------|----------------|
| **D1** ✅ | **What is Baseline 2's fixed tool sequence?** | `configs/experiment.json` → `fixed_tool_sequence` | **Decided 2026-10-05: `["data_inspection", "python_analysis"]`**, then the final answer. The LLM fills arguments. | Defines the "no adaptation" baseline. Chosen as the standard inspect-then-compute workflow (the path the dynamic agent actually takes in the dev runs), so the comparison measures what adaptation adds, not a deliberately weak baseline. Revisit if the tool set changes. |
| D1b | In fixed mode, does the LLM fill the tool *arguments*? | `AgentConfig.fixed_fill_arguments_with_llm` | `true` | `true` isolates the *tool choice*; `false` makes any tool that needs arguments fail, so it would measure argument-writing instead. |
| D2 | Fixed + verification cell: is revision on? | `configs/experiment.json` → `fixed_verification` | off | With a fixed policy a revision cannot change the tool, so "revise" is undefined. Define one or leave off. |
| D3 | How much of each tool result the LLM sees | `agent/state.py` → `MAX_OBSERVATION_DATA_CHARS`; per-tool `describe_result()` in `tools/` | 800 chars per result | Bigger = model reads more of each result, but prompts (tokens/cost) grow. Every action is kept in the prompt, so prompt size grows with the number of steps. |
| D4 | How strict verification is | `agent/answer_checks.py` (`SMALL_INTEGER_LIMIT`, exempt numbers), `DuplicateSensitivityStrategy`, `AgentConfig.disabled_verification_checks` | Every stated number ≥ 11 must be returned by a step (tool output, not the code or query sent to it; numbers the task states may be repeated); since 2026-10-11 the answer must also declare its `source_steps`, which the provenance check verifies against the steps' output (no declaration = "source undetermined", returned but not a pass); unacknowledged duplicates that change a result are `unstable` (since 2026-10-11; a FAIL before) | Stricter = more errors caught but more false alarms (extra steps). Duplicates are only "errors" if the task intends them to be. |
| D5 | How much of the table Baseline 1 sees | `configs/experiment.json` → `no_tools_max_rows` | 20 rows | Too little = strawman baseline; the full table = a strong baseline on small data. |
| D6 | How answers are judged | `evaluation/scoring.py`, ground-truth types in `evaluation/tasks.py` | number within tolerance / contains-all / manual | Determines success and accuracy. Visualization tasks are `manual` (not auto-scored). |
| D7 | Metric definitions | `evaluation/metrics.py` (docstring) | Recovery = first answer wrong → final right; verification = detection + false-alarm rate; tool appropriateness = selected ∈ `valid_tools` | These become the definitions in the report; they should be reviewed and stated in it. |
| **D8** | **Review the task set**: questions, ground truth, tolerances, and `valid_tools` | `scripts/build_benchmark_tasks.py` and `scripts/build_dsbench_tasks.py` (edit generators, then regenerate; never hand-edit generated JSON) | **40-task candidate set built** in `data/benchmark_tasks.json`: 10 answer-checked DSBench adaptations plus 30 tasks over four UCI CC BY 4.0 datasets; category counts are 8 each. The original 19-task synthetic set remains in `data/tasks.json` for development. | Run both generators with `--check` and have a teammate manually review questions/ground truth. Eight chart tasks require human scoring. The proposal's plan of about 40 tasks and a second data source is now represented in the candidate set. |
| D9 | `seed`, `repeats`, `max_steps`, `max_revisions` (revisions after a check result; tool errors have their own budget `max_tool_error_retries` = 2, an `AgentConfig` default that this file cannot set yet) | `configs/experiment.json` | 0, 1, 8, 2 | More repeats = tighter confidence intervals but more API cost. Report them with results. |

## Known limitations left as they are

* `python_analysis` runs on the shared dataframe, so `df['x'] = ...` inside a
  snippet persists into later steps (while `df = df.dropna()` does not). Decide
  whether transformations should persist or each call should get a copy.
* Statistical results other than Pearson r and the mean/CI are not
  independently recomputed; visualization and data-inspection outputs are
  checked only for execution errors.
* "Tool selection appropriateness" is the coarse task-level notion (D7); a
  step-level judgement of suitability given the state needs human or rubric
  review.
