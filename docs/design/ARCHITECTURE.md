# ARCHITECTURE

Technical reference for **Adaptive Data Analysis Agent** (COMP7608B). It exists so that a new
task does not require re-reading the whole repository: read this file, then open only the
files it points to. The course requirements are `docs/course/project_requirement.markdown`; the research
proposal is `docs/course/proposal.markdown`; a Chinese walkthrough for teammates is in `docs/team/INTRODUCTION.md`.

Core implementation status as of 2026-10-05; benchmark data status as of 2026-10-26:

* Implemented: the agent loop, the five semantic tools (including `sql_analysis`), a **shared working
  dataset** that cleaning steps hand to later tools, a **cross-tool check** (a result is recomputed
  with another tool and the two are compared), step and final-answer verification, adaptive revision,
  the FastAPI backend, the Vue debugging UI with a **system selector for the four baselines**.
* Tests: `pytest` 303 passed; `vitest` 70 passed; `npm run build` succeeds.
* Real-model runs: four development runs with DeepSeek (T06, T09, T17, T19 in `outputs/dev_runs/`).
  They were made before the working dataset existed; they have not been re-run since.
* The formal benchmark candidate has 40 tasks: 10 answer-checked DSBench adaptations and 30 tasks on four UCI CC BY 4.0 datasets. The 19-task `dirty_sales.csv` set remains for development.
* The benchmark task generators and dataset paths have been checked, but the real-model experiment has **not** been run. `configs/experiment.json` still sets `repeats` to 1; the proposal calls for 3.
* Eight chart tasks require human scoring. The benchmark currently has 28 tasks with explicit data-quality conditions.

---

## 1. What the system does

An LLM (DeepSeek) analyses a tabular dataset by choosing, **one step at a time**, among four
semantic tools. After each step the result is folded into an explicit `AnalysisState`, checked
by executable verifiers, and the next decision is made from the updated state. If a check
fails, the agent revises: the failure reaches the next decision and the model changes its
approach. The research question is whether dynamic tool selection + verification + adaptive
revision improve accuracy, robustness and efficiency over simpler strategies.

```
Vue frontend (frontend/)            renders what the backend returns; contains no reasoning
      | HTTP  GET /api/systems, POST /api/analyze
FastAPI backend (backend/api/)      thin: pick a system, load dataset, run, shape the response
      |
evaluation/runner.build_system      one constructor for the four baselines (shared with the runner)
      |
Agent (agent/)  or  NoToolsBaseline (baselines/)
   Agent.run  --> TaskUnderstander --> loop { ToolSelector -> ToolExecutor -> state update
                                              -> Verifier -> (Reviser) }  --> final answer check
      |
Tools (tools/)                      data_inspection | python_analysis | sql_analysis | statistical_analysis | visualization
      all tools read and write one shared working dataset (AnalysisState.dataframe)
```

Design rules that shape the code:

* Five semantic tools; low-level library calls are not exposed as tools. The tool choice is
  itself a research variable, so new capability goes inside an existing tool. SQL is a separate
  tool because it is a different computation path (declarative, read-only), which the cross-tool
  check needs.
* The LLM chooses the next tool and its arguments. Code only validates: the tool exists, required
  arguments are present, an identical failed call is not repeated unchanged.
* No fixed tool sequence in the agent. The only fixed policy is the Baseline 2 replay
  (`FixedSequenceSelector`), which is configuration.
* Verification is executable (recomputation, range checks, execution status, consistency
  re-runs), never "ask the LLM whether it is right".
* Every capability that the 2x2 ablation toggles is a switch in `AgentConfig`, not duplicated code.
* A system is a configuration (`configs/experiment.json`), not code. The web UI, the API and the
  experiment runner all construct systems through the same function.
* API keys come only from environment variables.

---

## 2. Repository map

| Path | Responsibility |
|---|---|
| `agent/core.py` | `Agent` + `AgentConfig`: the orchestration loop. Contains no selection/execution/verification logic. |
| `agent/state.py` | `AnalysisState` (working memory, including the **shared working dataset** and its change log) and its record types. Pure bookkeeping, no LLM calls. |
| `agent/state_view.py` | Renders `AnalysisState` to the text a decision is made from (`render_state_for_llm`). |
| `agent/state_update.py` | "Observation -> state update": data-quality findings from inspection output / verification failures. |
| `agent/selector.py` | `ToolSelector` (LLM-driven, guardrailed) and `FixedSequenceSelector` (Baseline 2). |
| `agent/executor.py` | `ToolExecutor`: the only place a tool is called; validates args, times it, applies a replaced working dataset, builds the LLM-facing `view`. |
| `agent/verifier.py` | Step-level verification strategies + `Verifier` (`verify`, `verify_final`). |
| `agent/answer_checks.py` | Final-answer checks: analysis support, numeric grounding. |
| `agent/numbers.py` | Extract/compare numbers in free text (rounding-aware). Used by grounding check and scoring. |
| `agent/revision.py` | `Reviser`: revision budget + strategy label. Does **not** choose the next tool. |
| `agent/understanding.py` | `TaskUnderstander`: one LLM call -> objective, expected output, hints. |
| `agent/llm.py` | `LLMInterface`, `DeepSeekLLM`, `OpenAICompatibleLLM`, `MockLLM`, `LLMUsage`, `build_llm_from_env`. |
| `agent/demo_llm.py` | `LLM_PROVIDER=demo`: deterministic rule-based stand-in for the model (UI trial only). |
| `agent/events.py` | `EventType`, `AgentEvent`: the internal event log. |
| `agent/trajectory.py` | Derives user-facing **steps** + `AnalysisState` snapshot from a finished run. |
| `tools/base.py` | `Tool`, `ToolSpec`, `ToolResult` (may carry a replaced working dataset), `ToolStatus`, `format_number`, `truncate`, `compact_json`. |
| `tools/registry.py` | `ToolRegistry` and `default_tools()` (the four tools). |
| `tools/data_inspection.py` | `overview`, `schema`, `missing`, `duplicates`, `describe`, `quality` (data-quality report). |
| `tools/python_analysis.py` | Sandboxed pandas/numpy snippet execution. Reassigning `df` replaces the working dataset. |
| `tools/sql_analysis.py` | Read-only SQL SELECT over the working dataset (SQLite in memory, table `data`). Returns a scalar or rows. |
| `tools/statistical_analysis.py` | Welch t-test, Pearson, chi-square, mean CI (scipy). |
| `tools/visualization.py` | Histogram/bar/scatter/line/box -> PNG + numeric summary. |
| `baselines/no_tools.py` | Baseline 1: LLM without tools (`NoToolsBaseline`). |
| `evaluation/runner.py` | `SystemSpec`, `ExperimentConfig`, `load_experiment_config`, **`build_system`** (the only place systems are constructed), `with_overrides`, `run_one`, `run_experiment`. |
| `evaluation/tasks.py` | Task schema/loader for `data/tasks.json`. |
| `evaluation/scoring.py` | Judge the `FINAL_ANSWER` line vs ground truth (`number`, `contains_all`, `categorical`, `manual`). |
| `evaluation/metrics.py` | `RunRecord`, the metric groups and the planned paired comparisons. |
| `evaluation/tool_evidence.py` | Capabilities and strategy events read from a run's record. |
| `evaluation/uncertainty.py` | Task-level bootstrap intervals and paired differences. |
| `backend/api/main.py` | FastAPI app: `/api/health`, `/api/systems`, `/api/analyze`, static `/artifacts`. Loads `.env`. |
| `backend/api/schemas.py` | Pydantic request/response models (`AnalyzeRequest.system`, `SystemsResponse`, ...). |
| `backend/api/service.py` | `list_systems`, `resolve_system`, `run_analysis`, `load_dataset`; assembles the response. |
| `frontend/src/App.vue` | Page: form (task, system selector, dataset), task card, timeline, answer card, state panel. |
| `frontend/src/api.js` | `getHealth`, `getSystems`, `analyze`, `artifactUrl` (`VITE_API_BASE`, default `http://localhost:8000`). |
| `frontend/src/components/StepTimeline.vue`, `StepCard.vue`, `AnalysisStatePanel.vue` | Collapsible step timeline and the separate Analysis State panel. |
| `frontend/src/format.js` | Display helpers (labels, icons, status, summaries). Formats only; never invents values. |
| `frontend/dist/` | Built production bundle of the frontend (`npm run build`). |
| `configs/experiment.json` | Experiment definition: `systems` (the six systems, including the four baselines), `ui_systems` (the four the UI offers), seed, repeats, limits, D1 fixed sequence. |
| `data/dirty_sales.csv` | Synthetic 235-row sales table with injected quality issues (tracked in git). Generated by `scripts/generate_dirty_dataset.py`. Dev dataset. |
| `data/tasks.json` | 19 generated development tasks on `dirty_sales.csv`. Edit `scripts/build_tasks.py`, never the JSON. |
| `data/benchmark_tasks.json` | Formal 40-task candidate set used by the experiment config: 10 DSBench adaptations + 30 UCI tasks. Generated by the benchmark scripts. |
| `data/public/` | Four UCI source archives, attributed CSV extracts, controlled quality variants and the 30 public task definitions. |
| `docs/evaluation/EVALUATION_WEAKNESSES.md` | Known evaluation weaknesses, their fixes and status; start here before changing the evaluation. |
| `data/dsbench/` | Three source-derived CSVs and 10 answer-checked DSBench task adaptations. Original benchmark archive and source files are tracked under `raw/` so group members share them (third-party, research use only). |
| `data/sample.csv`, `data/sales.csv` | Small clean samples (`sample.csv` is the UI's default dataset). |
| `scripts/` | `build_tasks.py`, `build_dsbench_tasks.py`, `build_benchmark_tasks.py`, `generate_dirty_dataset.py`, `run_eval.py`, `setup.ps1`, `run.ps1`, `test.ps1`. |
| `outputs/` | Generated: `plots/` (served at `/artifacts`), `dev_runs/` (4 saved DeepSeek runs). Not source. |
| `tests/` | Backend tests (`test_*.py`); `tests/support/` holds test doubles and the frontend fixture generator. |
| `setup.bat`, `run.bat` | Windows entry points (wrap `scripts/*.ps1`). |
| `requirements.txt`, `pyproject.toml` | Python dependencies and project metadata. |
| `.env.example` | Template for `.env` (API key variables). `.env` itself is git-ignored. |
| `docs/design/DECISIONS.md` | Experimental-design decisions (D1-D9), each marked `DECISION[Dn]` in code. D1 is decided. |
| `docs/course/project_requirement.markdown`, `docs/course/proposal.markdown` | Course requirements and the research proposal (LaTeX source). |
| `README.md`, `docs/team/INTRODUCTION.md`, `docs/archive/explain.md` | Setup and usage / Chinese walkthrough (incl. the four baselines, §8) / notes. |
| `workrule.txt`, `linshi.txt` | Team working notes; not system code. |

---

## 3. Runtime workflow (call order)

`POST /api/analyze` -> `service.run_analysis(request)`:

1. `resolve_system(request.system or "full_system", request.config)`: finds the system in
   `configs/experiment.json` and applies per-request overrides (`evaluation/runner.with_overrides`).
   Unknown name, or overrides on `no_tools`, -> `ValueError` -> HTTP 400.
2. `load_dataset` (`sample` = `data/sample.csv`, or `csv_text` uploaded by the frontend).
3. `build_system(spec, experiment_config, llm, tools=ToolRegistry(...))` -> an `Agent`
   (`kind: agent`) or a `NoToolsBaseline` (`kind: no_tools`). Visualization writes to `outputs/plots`.
4. `system.run(task, df)`:
   - **Agent** (`agent/core.py`, `Agent._run`):
     1. Create `AnalysisState`; event `TASK_STARTED`.
     2. `_understand_task` -> `TaskUnderstander.understand` (1 LLM call, 2 attempts, explicit fallback
        to the raw task) -> sets `current_objective`, `expected_output`, `candidate_operations`;
        ambiguities go to `unresolved_questions`; event `TASK_UNDERSTOOD`.
     3. **Loop** `while step_count < max_steps` (default 8):
        1. `state.next_step()`.
        2. `selector.select(state)` -> `ToolSelector` (see §5) or `FixedSequenceSelector` (Baseline 2).
        3. `_absorb_decision`: model's `interpretation` -> previous `CompletedAction`; model-reported
           findings -> `state.findings` (`source="llm"`); `next_objective` -> `current_subtask`.
        4. Event `TOOL_SELECTED` (with candidates).
        5. If `action == "final_answer"` -> `_handle_final_answer` (step 6). Otherwise
           `record_tool_selection`, then `_execute_and_verify`:
           - `ToolExecutor.execute`: remembers the working dataset the tool sees
             (`state.last_input_dataframe`), validates args, `tool.run`; if the tool returned a replaced
             working dataset, `state.set_working_dataframe` makes it the dataset every later tool reads
             (logged in `working_frame_changes`); then `describe_result` (the `view`) ->
             `state.record_observation`. Events `TOOL_STARTED`, `TOOL_COMPLETED`.
           - `state_update.update_after_observation` -> new findings; event `STATE_UPDATED`.
           - If verification enabled: `Verifier.verify` -> `state.record_verification`;
             `update_after_verification` may add a finding; events `VERIFICATION_STARTED/COMPLETED`.
           - Outcome `failure`: the step's change to the working dataset is undone
             (`rollback_working_dataframe`, event `DATA_ROLLED_BACK`).
           - Outcome `failure` or `unstable`, and revision enabled: `_revise` -> `Reviser.decide` ->
             `state.record_revision`; event `REVISION_STARTED`. Control returns to step 1 of the loop; the
             reason is now in the state the next decision reads. A used-up budget refuses the retry
             (recorded, not counted) but does not end the run.
           - Outcome `unable_to_check`, `pass_disclosed`, `pass`: nothing further; the loop continues.
        6. `_handle_final_answer`: record the attempt; if verification enabled `Verifier.verify_final`
           (answer_support + answer_provenance + answer_grounding), given the `source_steps` the model
           declared with the answer. Outcome `pass`, `pass_disclosed` or `unable_to_check`
           -> accept with that outcome, event `FINAL_RESULT`, return.
           `failure` or `unstable` -> `_revise`; if a retry is granted the answer is recorded as rejected
           and the loop continues, otherwise it is returned anyway with its outcome (`verified=False`).
     4. Loop exhausted -> best-effort answer (`origin="max_steps"`, outcome `unchecked`).
   - **NoToolsBaseline** (`baselines/no_tools.py`): one LLM call over a preview of the table; returns an
     `AnalysisState` with no observations, so the same log and trajectory code handles it.
5. `Agent.run` attaches the LLM usage delta to the state (`state.llm_usage`).
6. `service` builds `AnalyzeResponse`: `system` and `system_label`, legacy record lists
   (`state.to_log_dict()`), `working_frame_changes`, plus `build_trajectory`,
   `analysis_state_snapshot`, `final_answer_summary`.
7. Frontend: `getSystems` fills the selector at load; `analyze` sends `system` -> `App.vue` ->
   `StepTimeline` -> `StepCard*` + `AnalysisStatePanel`.

Decision loop in one picture:

```
AnalysisState --state_view--> prompt --DeepSeek--> SelectorDecision --validate--> ToolExecutor
      ^                                                                              |
      |                                  working dataset replaced? -> set_working_dataframe
      |                                                                              |
      |                                                                          Observation
      +------ state_update <------ Verifier (one of five outcomes) <------------------+
                                        | failure / unstable -> Reviser (record, budget) -> back to prompt
                                        | failure -> the step's data change is undone
```

---

## 4. Core data structures

**`AnalysisState`** (`agent/state.py`) is the agent's *working memory*. The LLM keeps nothing
between calls; each decision re-renders this object. Fields: `task`, `dataframe` (**the shared working
dataset** every tool reads), `dataset_info` (the input's shape, never changed), `current_objective`,
`expected_output`, `candidate_operations`, `current_subtask`, `subtask_history`,
`completed_actions: list[CompletedAction]`, `findings: list[DataQualityFinding]`, `observations`,
`tool_selections`, `verifications`, `revisions`, `answer_attempts`, `events`, `intermediate_results`,
`failures`, `unresolved_questions`, `step_count`, `revision_count`, `final_answer`, `llm_usage`,
`working_frame_changes` (log of every replacement of the working dataset), `last_input_dataframe`
(the dataset the most recent tool ran on; not logged). Helpers: `record_*`, `set_working_dataframe`,
`set_subtask`, `annotate_last_action`, `add_finding` (deduplicated), `failed_actions()`,
`verification_status()`, `cost()`, `to_log_dict()`, `summary_for_llm()` (delegates to `state_view`).

Records: `Observation` (raw `data`, `summary`, LLM-facing `view`), `ToolSelectionRecord`
(reason, candidates, scores, `next_objective`), `CompletedAction` (tool, arguments, subtask, status,
`result_view`, `verification`, `interpretation`; `.failed`), `DataQualityFinding`
(`kind`, `column`, `count`, `source` in {inspection, verification, llm}), `VerificationResult`
(`passed`, `method`, `reason`, `evidence`, `confidence`, `scope` in {step, final}), `RevisionRecord`,
`AnswerAttempt` (`answer`, `outcome`, `verified` (derived from `outcome`), `accepted`, `origin` in
{selector, max_steps}, `provenance`). `VerificationResult` carries `outcome`, `issues` and the derived `passed`;
`RevisionRecord` carries `trigger` and `budget`.

**Working dataset.** A tool that replaces the dataset returns it in `ToolResult.dataframe`. Today only
`python_analysis` does so. The snippet runs on a **copy** of the working dataset; afterwards the tool
compares what `df` holds with the frame it received (labels, dtypes, values) and returns it if anything
differs: a reassignment, or an in-place edit, including one that keeps the shape (`fillna`, a type
conversion). A reassignment that changes nothing is not a change. Each change is recorded as
`{step, tool, rows_before, rows_after, columns_before, columns_after, in_place, code}`.
`AnalysisState.initial_dataframe` keeps the dataset as the run received it and is never modified, so
replaying the logged calls from it reproduces the working dataset; `last_input_dataframe` is the frame
the latest tool received, unchanged by that tool.

**Step trajectory vs. state.** `AnalysisState` = what decisions are made *from*. The trajectory
(`agent/trajectory.py`) = what the agent *did*, derived after the run from records + events. It holds
no state of its own. `TrajectoryStep` fields: `step_id`, `step_index` (0 = task understanding),
`step_type` (`task_understanding` | `tool_action` | `final_answer`), `title`, `status`
(`completed` | `failed` | `verification_failed` | `rejected` | `accepted_with_warning`), `tool_name`,
`objective`, `subtask`, `selection`, `arguments`, `observation`, `state_update`, `verification`,
`revision`, `answer`, `understanding`, `error`, `timestamp`, `latency_ms`, `events`. A rejected
final answer is its own step; the max-steps fallback answer is a separate final step.

**Events** (`agent/events.py`): `TASK_STARTED`, `TASK_UNDERSTOOD`, `TOOL_SELECTED`, `TOOL_STARTED`,
`TOOL_COMPLETED`, `STATE_UPDATED`, `VERIFICATION_STARTED`, `VERIFICATION_COMPLETED`,
`REVISION_STARTED`, `FINAL_RESULT`. Each carries the step number it happened in; the trajectory
maps them to `task_understanding, tool_selection, tool_execution, observation, state_update,
verification, revision, final_answer`.

---

## 5. Dynamic tool selection

Implemented in `agent/selector.py::ToolSelector`. **The model chooses; code validates.** No code
scores, ranks or picks tools.

*Prompt* (`ToolSelector.build_prompt`, system prompt `_SELECTION_SYSTEM_PROMPT`): tool cards (name,
description, capabilities, input schema, required args, output, and the static priors
`prior_expected_reliability` / `prior_estimated_cost`) + `render_state_for_llm(state)`
(`agent/state_view.py`): task, objective, expected output, current subtask, the dataset's input
shape and the **working dataset's current shape** (with the steps that changed it), data-quality
findings, completed actions (arguments, status, verification, purpose, result view, interpretation),
failed attempts, rejected final answers, verification status, last revision, unresolved questions.
Each result is capped at `MAX_OBSERVATION_DATA_CHARS = 800` (`agent/state.py`). All completed actions
stay in the prompt, so prompt size grows with steps. No total prompt-length limit is set in code and
`max_tokens` is not set; the bound comes from `max_steps` and the caps above.

The prompt tells the model how to cross-check: compute the same quantity with a different tool and pass
`check_of` = the step number of the original scalar result (see `_SELECTION_SYSTEM_PROMPT`).

*Model output contract* (JSON): `interpretation`, `next_objective`, `candidates[]` (one entry per tool:
`relevance`, `expected_reliability`, `estimated_cost`, `rationale`), `action` (`call_tool` |
`final_answer`), `selected_tool`, `arguments`, `confidence`, `reason`, optional
`data_quality_findings`. `final_answer` carries `final_answer` + `reason`. The legacy keys `tool` and
top-level scores are still accepted.

*Guardrails* (`ToolSelector._parse_and_validate`): tool exists in registry; required arguments present;
an **identical call that already failed** (error or failed verification) is rejected unless an action has
succeeded since (`_repeats_failed_action`); scores clamped to [0,1]; unknown/duplicate candidates dropped;
static priors attached to each candidate for later comparison. On violation the model is re-prompted with
the error (2 attempts, `select`), then falls back to `data_inspection` (explicit `guardrail fallback`
reason).

*Fixed policy* (`FixedSequenceSelector`, Baseline 2): replays `fixed_tool_sequence`
(`["data_inspection", "python_analysis"]`, DECISION D1); if `llm` and `registry` are given the LLM fills
**only the arguments** of tools that have required arguments (`AgentConfig.fixed_fill_arguments_with_llm`).
When the sequence is exhausted the agent writes the answer. An empty sequence makes `Agent` raise.

---

## 6. Tools

Contract (`tools/base.py`): `Tool.run(state, **kwargs) -> ToolResult` (must catch expected errors and
return `ToolStatus.ERROR`); `input_schema`; `required_arguments`; `capabilities`; static
`estimated_cost` / `expected_reliability` (priors); `describe_result(data, max_chars)` = the compact
text the LLM reads (never a raw DataFrame or image). All tools read `state.dataframe`, the shared working
dataset. A tool may return `ToolResult.dataframe` to replace it.

| Tool | Does | Key arguments | Notes |
|---|---|---|---|
| `data_inspection` | `overview`, `schema`, `missing`, `duplicates`, `describe`, `quality`. The quality report flags missing values, whole-row duplicates, text columns holding numbers (`non_numeric_text`), outliers (3xIQR), negative values. | `aspect`, `columns` | Reports, never cleans. With `columns` set, duplicates are over those columns only and labelled `duplicates_in_columns` ("NOT whole-row"). |
| `sql_analysis` | One read-only `SELECT` (or `WITH ... SELECT`) over the working dataset, as table `data`. Returns a single value for a 1x1 result, otherwise rows (capped at 1000, marked truncated). Also the independent path for the cross-check. Each call builds an in-memory SQLite copy of the working dataset. | `query`, optional `check_of` | Only one statement; `PRAGMA query_only`. Rejects a `;` even inside a string literal (simplification). No statistical functions. Text in numeric columns must be `CAST`; `CAST('unknown' AS REAL)` is 0. |
| `python_analysis` | Filtering, cleaning, grouping, aggregation, numeric work via a pandas/numpy snippet assigning `result`. | `code` | Restricted builtins (no `print`); imports limited to numpy, pandas, scipy, math, statistics, itertools, collections; `df, pd, np, scipy, stats` preloaded. **Assigning `df` to a DataFrame (e.g. `df = df.dropna()`) replaces the working dataset for all later steps**; in-place edits that change the shape do too. Edits to existing values in place are not recorded. |
| `statistical_analysis` | `ttest_ind` (Welch), `pearsonr`, `chi2_contingency`, `describe_ci`. | `test`, `columns`, `group_by`, `groups`, `confidence` | Reads the **working dataset**. On the raw `dirty_sales` table a text column (`sales`) errors until a cleaning step has replaced it. |
| `visualization` | `histogram`, `bar`, `scatter`, `line`, `box` -> PNG in `outputs/plots` (served at `/artifacts`). | `kind`, `x`, `y`, `group_by` | Reads the working dataset. Also returns the plotted numbers (bin counts, box stats + outliers, scatter r, line endpoints) so the LLM can "see" the plot. |

---

## 7. Verification and revision

*Check outcomes* (2026-10-11; `agent/state.py`, docs/design/RELIABILITY.md section 5). Every check ends in one of
`failure`, `unstable`, `unable_to_check`, `pass_disclosed`, `pass`. Several checks combine to the worst one
(in that order); `VerificationResult.issues` keeps every check that did not plainly pass, and all their
reasons go to the model. `passed` (checks) and `verified` (answers) are derived from the outcome and decide
nothing: `passed` is true only for the two passing outcomes; `verified` is true for those, false for
`unstable`/`failure`, and null for an unchecked answer. Only `failure` and `unstable` hold an answer back or
start a revision; only `failure` undoes the step's change to the working dataset
(`AnalysisState.rollback_working_dataframe`, event `DATA_ROLLED_BACK`).

*Step verification* (`agent/verifier.py`, `Verifier.verify`): every applicable strategy runs; the worst
outcome determines `method`, and `reason` lists every problem.
- `ExecutionStatusStrategy`: tool returned an error.
- `NumericConstraintStrategy`: `r` in [-1,1], `p_value` in [0,1], finite numbers.
- `RecomputationStrategy`: independent recomputation for `pearsonr` and `describe_ci` (mean).
- `SuspiciousOutputStrategy` (python): `None`/NaN/empty results, NaN in a series.
- `DuplicateSensitivityStrategy` (python): re-runs the snippet on the frame it **received** (`state.last_input_dataframe`,
  de-duplicated) and fails if the result changes and the code does not call `drop_duplicates`
  (DECISION D4). Checking the input rather than the output matters: a cleaning snippet can remove the
  duplicate rows itself, and the check must still see that the answer depended on them.
- `CrossCheckStrategy` (any tool): a call whose arguments carry `check_of` (the step number of an
  earlier result) is compared with that result. Either side may be one number, named numbers (a Series,
  a dict, a one-row table) or a table; numbers that share a name are compared by name, otherwise by value,
  within relative 1e-6. Agreement passes; a disagreement is a `failure` with both values in the reason.
  A reference that does not exist, a side without numbers, or two sets of several unnamed numbers that
  cannot be paired is `unable_to_check`. No LLM is involved. The agent chooses the second method; the strategy
  only compares. Passing checks are merged into one verification result (method
  `execution_status+...+cross_check`), so the cross-check's own evidence is read from the
  `CrossCheckStrategy` result itself.

Revision labels: a failed cross-check is labelled `resolve_cross_tool_disagreement`.

Coverage gaps: `ttest_ind`, `chi2_contingency`, inspection and visualization outputs are only checked
for errors/ranges. The cross-check covers scalars that SQL can compute (sums, counts, means, grouped
values). It cannot cover p-values or other statistical tests, because SQLite has no statistical functions.
The check is optional: the agent must ask for it with `check_of`; nothing forces it.

*Final-answer verification* (`Verifier.verify_final(state, answer, source_steps)`, `agent/answer_checks.py`),
three checks since 2026-10-11:

- `AnalysisSupportCheck`: the answer is not empty and some tool ran successfully.
- `AnswerProvenanceCheck` (`agent/provenance.py`): the model declares `source_steps` with its answer.
  The declaration is a statement to check, not evidence. A declared step becomes a *verified* source
  only if its **output** contains a number the answer states (or the single label it returned). The
  *source chain* is the verified steps plus every earlier step whose change to the working dataset is
  still in effect (a rolled-back change is not). Outcomes: a declared step that does not exist or
  raised, a number returned only by an undeclared step (source conflict), a failed step in the chain
  or an unresolved cross-check disagreement with a source step -> `failure`; an unstable step in the
  chain -> `unstable`; no declaration, or nothing in the answer can be tied to the declared output
  -> `unable_to_check` ("source undetermined": returned, not a pass); a verified source step whose
  own check could not be done -> `unable_to_check` with status `verified_incomplete`; otherwise `pass` /
  `pass_disclosed`. A failure outside the chain does not count, and an *upstream* step that merely
  could not be checked (a cleaning snippet returning `None`) is recorded in `unchecked_upstream_steps`
  without changing the outcome: no check examines what any cleaning step did to the data.
  `evaluation/metrics.py::source_declarations` reports how often answers declared no source. When nothing is declared, candidate
  steps are *inferred* by number matching and stored separately as a guess. The record
  (`declared_source_steps`, `verified_source_steps`, `inferred_source_steps`, `source_chain`, `status`,
  per-number detail) is kept in `AnswerAttempt.provenance`, the check's evidence, the events, the
  trajectory and the API (`answer.provenance`).
- `NumericGroundingCheck`: every stated number must be something a successful step **returned**
  (tool output without the echoed `code`/`query`), or a number the task states (reported separately as
  `task_numbers`); exempt: integers <= 10, 0.1/0.05/0.01/0.001/0.0001, 90/95/99 %.

Passing these checks means the answer can be traced to executed steps. It does not mean it is correct.
A fixed-order agent and a best-effort answer declare nothing, so their source is undetermined; runs
saved before 2026-10-11 have no provenance record and are read as `not_recorded`. Disable checks with
`AgentConfig.disabled_verification_checks`.

Other outcomes: `RecomputationStrategy` is `unable_to_check` when the recomputation itself raises;
`SuspiciousOutputStrategy` is `unable_to_check` for a snippet that returns `None` and changed the working
dataset (its product is the cleaned data); `DuplicateSensitivityStrategy` is `unstable` when the result
depends on duplicate rows, `pass_disclosed` with `keep_duplicates=true`, `unable_to_check` when the re-run
raises.

*Revision* (`agent/revision.py`, `Reviser.decide`): two separate budgets. A tool error may be retried
`max_tool_error_retries` times (default 2); a check that ended in `failure` or `unstable` may lead to
`max_revisions` revisions (default 2). A refused retry is recorded as `give_up` and counts nothing. A
refused retry on a tool step does not end the run: the state tells the model that no retries of that kind
are left, and it may take another route within `max_steps`. A refused answer is returned with its outcome.
`unable_to_check` starts no revision. (Before 2026-10-11 there was one shared budget of `max_revisions`.)
`Reviser` labels the strategy from the failing method
(`retry_with_corrected_arguments`, `try_alternate_tool_or_recompute`, `revisit_assumption`,
`recompute_with_data_cleaning`, `gather_supporting_evidence`, `recompute_unsupported_values`). It never
picks the next tool: the selector re-decides from the state that now contains the failure. Both
budgets are per run, not per failure. Revision therefore changes behaviour only
through what the state shows the model; nothing forces a different tool.

Independent switches in `AgentConfig`: `verification_enabled`, `revision_enabled`,
`tool_selection_mode` (`dynamic`|`fixed`), `task_understanding_enabled`, `max_steps`, `max_revisions`.
These implement Baselines 2/3 and the 2x2 (+ revision-off) ablation.

---

## 8. LLM abstraction

`agent/llm.py::LLMInterface.complete(system, user) -> str`, `complete_json` (tolerates code fences),
`usage` (`LLMUsage`: calls, tokens, latency; updated by implementations).
- `DeepSeekLLM` (default real provider): OpenAI-compatible client, `temperature=0`. Env:
  `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` (`deepseek-chat`), `DEEPSEEK_BASE_URL`. `LLM_API_KEY`/
  `LLM_MODEL`/`LLM_BASE_URL` configure the generic OpenAI-compatible class.
- `MockLLM`: scripted responses (tests, and `LLM_PROVIDER=mock` demo of one inspection step).
- `DemoLLM` (`LLM_PROVIDER=demo`): rule-based decisions reading the rendered state; for trying the UI
  without an API only; ignores the task text; needs the bundled sample dataset.

`LLM_PROVIDER` selects the provider (`deepseek` | `demo` | `mock`; **default `mock`**). `.env` is loaded by
`backend/api/main.py`; real env vars win over `.env`. Nothing is hard-coded.

---

## 9. API contract

- `GET /api/health` -> `{status, llm_provider}`.
- `GET /api/systems` -> `{systems: [{name, label, description, kind}], default}`: the systems the UI offers
  (`ui_systems` in `configs/experiment.json`), in order. `default` is `full_system`.
- `POST /api/analyze` body `{task, dataset:{kind:"sample"|"csv_text", csv_text?}, system?, config?}`.
  - `system`: a name from `/api/systems` or any other system in the experiment config. Default `full_system`.
  - `config` overrides agent settings for this run only: `max_steps, max_revisions, tool_selection_mode,
    fixed_tool_sequence, verification_enabled, revision_enabled` (`backend/api/schemas.py`). Not allowed for `no_tools`.
- Response (`AnalyzeResponse`): `system`, `system_label`, `working_frame_changes`, legacy lists
  (`tool_selections, observations, verifications, revisions, events, failures, unresolved_questions,
  artifacts`), plus `answer`, `trajectory[]`, `analysis_state`, `cost`. Plot URLs are
  `/artifacts/<file>.png`. No API keys, prompts or raw dataframe are returned.
- Errors: 400 for bad input (`ValueError`: empty task, unknown system, overrides on `no_tools`, bad CSV,
  fixed system with no sequence), 500 for unexpected agent failures.
- One-shot response; no streaming (the event log is shaped so SSE/WebSocket can be added later).

---

## 10. Frontend

Vue 3 + Vite, no state library. `App.vue` loads the health check and the system list on mount, then holds
form state and the response. It renders, in order: the form (task, **System** dropdown with the selected
system's description, dataset, start button), the task card (task, `System: <label>`, run summary),
`StepTimeline`, answer card, `AnalysisStatePanel`. `StepTimeline` owns which cards are expanded (all
collapsed by default; expand/collapse all). `StepCard` is controlled (`expanded` prop, `toggle` event)
and renders sections only for data the step actually has: objective, selected tool + decision + metrics,
candidate table (model estimates next to static priors), arguments, observation (view, error, model
interpretation, plots), state update (new findings), verification, revision, status, internal events.
`AnalysisStatePanel` shows the working memory separately and states that it is not the step log.
Component tests use fixtures in `frontend/src/__fixtures__/`, generated from the **real** backend by
`tests/support/frontend_fixture.py`; `tests/test_trajectory_api.py` fails if they drift from the API.
Commands: `npm run dev`, `npm test`, `npm run build` (in `frontend/`).

---

## 11. Evaluation subsystem and the four baselines (built, not yet run)

**The four baselines** are systems in `configs/experiment.json` (the UI offers them via `ui_systems`):

| Name | Label in UI | Kind | What it is |
|---|---|---|---|
| `no_tools` | B1 · LLM without tools | `no_tools` | `NoToolsBaseline`: a preview of the table (first 20 rows) and one LLM call. |
| `fixed_no_verification` | B2 · Fixed tool-use agent | agent | `tool_selection_mode=fixed`, sequence `data_inspection -> python_analysis` (D1). Verification and revision off. |
| `dynamic_no_verification` | B3 · Dynamic tool use, no verification | agent | Dynamic selection, verification off, revision off. |
| `full_system` | B4 · Proposed adaptive agent | agent | Dynamic, verification on, revision on. Equals `AgentConfig()` defaults. |

The 2x2 cells `fixed_verification` and `dynamic_verification_no_revision` are also in the config (not in the UI).
All systems are built by `evaluation/runner.build_system(spec, config, llm, tools=None)`. The web API and the
experiment runner both call it, so a system means the same thing in a demo run and in an experiment.
Per-request overrides go through `with_overrides`, which returns a new spec and never changes the file.

**Evaluation pieces**

- `data/tasks.json`: 19 development tasks on `dirty_sales.csv` (categories: data_exploration 4, aggregation 5,
  statistical_analysis 4, visualization 3, multi_step 3). **Generated** by `scripts/build_tasks.py`: ground
  truth is computed in code (independent of the agent's tools) and cross-checked against stdlib `csv` in
  tests. Each task has `dataset`, `ground_truth`, `valid_tools` and `metadata` (`data_quality_conditions`,
  `expected_result_type`, `difficulty`, `multi_step`, `verification_requirements`). Tolerances are per task.
- `data/benchmark_tasks.json`: 40 formal candidate tasks (10 DSBench + 30 UCI), with eight tasks in
  each of the implementation's five categories. Twenty-eight tasks have data-quality conditions; U20–U27
  are human-scored chart tasks. `scripts/build_dsbench_tasks.py --check` and
  `scripts/build_benchmark_tasks.py --check` verify generated files and source data.
- `evaluation/scoring.py`: `number` (tolerance + rounding, `alternatives`, `accept_below`), `contains_all`, `categorical`, `manual` (not auto-judged). Only the `FINAL_ANSWER` line is judged when present.
  `number` counts an answer as correct if **any** number in it is within tolerance (see §12).
- `evaluation/metrics.py`: task success, result accuracy, recovery rate (first answer wrong -> final right),
  verification effectiveness (detection + false-alarm), tool-selection appropriateness (selected in
  `valid_tools`; coarse), efficiency (steps, tool calls, LLM calls, tokens, latency, cost per correct answer).
- `evaluation/runner.py` + `configs/experiment.json`: `repeats` = 3, `seed` = 0. `fixed_tool_sequence` =
  `["data_inspection", "python_analysis"]` (DECISION D1, decided 2026-10-05). The runner loads a dataset per
  task (`task.dataset`), so multi-dataset tasks need no code change.
- `scripts/run_eval.py` writes `outputs/eval/<timestamp>/` and refuses `LLM_PROVIDER=mock` unless `--allow-mock`.

---

## 12. Configuration, data and known issues

Environment (`.env`, see `.env.example`): `LLM_PROVIDER`, `DEEPSEEK_*`, `LLM_*`. Experiment settings and the
system definitions live in `configs/experiment.json`, not in code. Open design decisions: `docs/design/DECISIONS.md`.

Known issues / limitations (verified unless noted):
1. **Tools share one working dataset** (§4, §6), and the **cross-tool check** exists (§7). Whether the agent
   uses it is up to the model. In the first real run (2026-10-05, full system, T10) it asked for a SQL
   check, but the SQL query failed (no statistical functions), so no comparison happened.
13. **Repeated low-information steps.** The same run (T10) opened with four `data_inspection` calls about the
    same columns, each with different arguments. No guard blocks repeated *successful* calls, and no metric
    counts them yet.
14. **Execution errors dominate revisions.** Every revision in the saved real runs came from an execution error
    (a `print` in python code, a SQL syntax issue), not from a failed check. The old T17 run's single revision
    was also a `print` error. **No verification-triggered revision has been observed in a saved real run yet.**
15. **Python still allows `print`-style mistakes.** The prompt says no `print`; the sandbox then raises
    `NameError` and the step is retried.
2. (Fixed 2026-10-11.) `python_analysis` used to run on the shared frame and did not record in-place
   edits that kept the shape. It now runs on a copy and records every change of content.
3. Verification coverage is narrow (see §7); the duplicate check is a heuristic that looks for the
   string `drop_duplicates` in the code.
4. Prompt size grows with steps (all actions retained, D3).
5. Model-reported scores, interpretations and `llm` findings are unverified self-reports (source-labelled).
6. The repeat-failure guard blocks only byte-identical retries.
7. Only the final `AnalysisState` is exported, not a snapshot after every step.
8. Real-model runs vary between repeats even at temperature 0; experiments need repeats.
9. The visualization tasks in `data/tasks.json` (T14, T16 `number`; T15 `contains_all`) are auto-scored,
   while `docs/design/DECISIONS.md` D6 says visualization tasks are `manual`. The two must be reconciled.
10. The data is synthetic (`scripts/generate_dirty_dataset.py`, fixed seed), not a public dataset (see §15).
11. `number` scoring accepts a wrong final answer if it also *mentions* the right number elsewhere
    (`evaluation/scoring.py`). The grading should look at the answer's primary value.
12. Source docstrings still cite a previous project-spec document in many places; these references are
    stale and carry no behaviour.

---

## 13. Extension points

| To change | Edit |
|---|---|
| What the model sees each step | `agent/state_view.py` (+ `MAX_OBSERVATION_DATA_CHARS` in `agent/state.py`) |
| How the model is told to choose | `_SELECTION_SYSTEM_PROMPT` and `build_prompt` in `agent/selector.py` |
| Selection guardrails | `_parse_and_validate`, `_repeats_failed_action` in `agent/selector.py` |
| A tool's behaviour / output shown to the LLM | the tool file + its `describe_result` |
| Whether a tool's output replaces the working dataset | the tool's `run` returns `ToolResult.dataframe`; bookkeeping in `agent/executor.py` and `AnalysisState.set_working_dataframe` |
| A new semantic tool | subclass `Tool` in `tools/`, register in `tools/registry.py::default_tools` and in `backend/api/service.py::_build_tool_registry`, add a label/icon in `frontend/src/format.js`, and add the name to the test doubles' `_TOOLS` (`tests/support/reactive_llm.py`, `agent/demo_llm.py`) |
| A new verification check | subclass `VerificationStrategy` in `agent/verifier.py` and add to `Verifier.__init__` (final answers: `agent/answer_checks.py`) |
| Revision behaviour | `agent/revision.py` (labels/budget); real recovery comes from what the state shows the model |
| What is extracted into findings | `agent/state_update.py` |
| Loop, ablation switches, termination | `agent/core.py` (`AgentConfig`) |
| What a baseline is, or which ones the UI offers | `configs/experiment.json` (`systems`, `ui_systems`); constructor in `evaluation/runner.py` |
| What the UI shows per step | `agent/trajectory.py` (data) + `frontend/src/components/StepCard.vue` (view) |
| New evaluation tasks | `scripts/build_tasks.py` then run it; ground truth from code |
| A new metric | `evaluation/metrics.py` |
| New LLM provider | implement `LLMInterface`; register in `build_llm_from_env` |

After changing the API shape, regenerate fixtures: `python -m tests.support.frontend_fixture`.

---

## 14. Testing map

Backend (`pytest`, ~5 s): `test_agent_core`, `test_final_answer_loop`, `test_understanding` (loop);
`test_sql_analysis` (read-only rule, scalar and rows results, reads the working dataset, truncation, syntax errors);
`test_cross_check` (agreeing and disagreeing tools, missing or later reference step, non-scalar reference,
no `check_of` means no check, revision label, the CAST pitfall);
`test_selector`, `test_selector_candidates`, `test_fixed_selector_arguments` (selection);
`test_dynamic_selection_tasks` (T06/T09/T17/T19 with a prompt-reactive test double: proves results reach
the next decision, tool choice changes after errors, failed verification triggers revision, no task-specific
code); `test_state`, `test_state_evolution`, `test_state_visibility`, `test_observation_views` (state and
tool views); `test_working_dataframe` (a cleaning step becomes the dataset later tools read; in-place
edits; duplicate check on the input frame; log and prompt); `test_verifier`, `test_verifier_data_quality`,
`test_answer_checks`, `test_numbers`, `test_revision`; `test_tools`, `test_registry`, `test_executor`;
`test_trajectory`, `test_trajectory_api`, `test_api`; `test_systems` (the four baselines: the UI list,
construction of each kind, overrides, Baseline 1 and 2 runs through the API service, the default system);
`test_evaluation_*`, `test_tasks_file`; `test_llm`, `test_demo_llm`.
Frontend (`npm test`, 70 tests): `format`, `StepCard`, `StepTimeline`, `AnalysisStatePanel`, `App` (incl.
the system selector).
Test doubles: `tests/support/reactive_llm.py` (decides only from the prompt),
`tests/support/frontend_fixture.py`. No test needs a real API key.

---

## 15. Gaps between the code and `docs/course/proposal.markdown` (as of 2026-10-05)

| Proposal item | Status | Note |
|---|---|---|
| Tool set includes an **SQL** querying tool (Dynamic Tool Selection; tool-use metadata) | Implemented | `sql_analysis` (five tools in total). Read-only, SQLite in memory. |
| "Comparing outputs obtained using alternative tools or methods" (Result Verification) | Partly implemented | `sql_analysis` plus `CrossCheckStrategy` compare scalar results (sums, counts, means). Not for statistical tests. Whether the agent uses it is up to the model; not yet measured. |
| **40 tasks**: ~10 adapted from DSBench, ~30 built from public tabular datasets | Candidate set implemented: 10 DSBench adaptations + 30 UCI tasks across four datasets | Manually review task wording, sources, `valid_tools`, and scoring. The original `dirty_sales` set stays the dev set. |
| Category coverage and quality issues | Eight tasks in each implementation category; 28 tasks have controlled quality conditions | The implementation categories are `data_exploration`, `aggregation`, `statistical_analysis`, `visualization`, and `multi_step`; the proposal uses different category names. The 8 chart tasks need human scoring. |
| Numeric answers: 5% relative tolerance | Per-task tolerances (relative 0.001 to 0.01, or absolute) | Either change the tasks to 5% or change the proposal. |
| Categorical answers: label matching | Not implemented (`number`, `contains_all`, `manual` only) | Add a `categorical` type. |
| Visualization tasks scored by chart type, variables, axes, conclusion | Not implemented; auto-scored as `number`/`contains_all` in the task file | See §12 item 9. |
| Tool-selection annotations calibrated by manual review | Not done | Requires a human pass over `valid_tools`. |
| Each system run **3 times**; mean and **bootstrap 95% CI** | `repeats` = 1; no bootstrap code | Set `repeats: 3`; add bootstrap CI to `evaluation/metrics.py`. |
| Verification effectiveness: detection rate and false-positive rate on incorrect intermediate or final results | Metric code exists | Needs labelled incorrect intermediate steps per task; none are labelled yet. |
| Recovery rate over initially failed trajectories | Implemented as first answer wrong -> final answer right | The proposal should state this definition. |
| Baselines 1-4 | Defined in `configs/experiment.json`, constructed by `build_system`, selectable in the UI and API | Not yet run as experiments. Baseline 2's policy is fixed by D1. |
| 2x2 ablation, revision-off | Configured in `configs/experiment.json` | Not yet run. |
| Efficiency: tool calls, steps, latency, tokens | Implemented (`evaluation/metrics.py`, `cost`) | Not yet measured across systems. |
| Task understanding, evolving state, trajectory logging, verification, revision, UI | Implemented | See §3-§10. |
