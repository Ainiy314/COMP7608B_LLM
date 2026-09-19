# ARCHITECTURE

Technical reference for **Adaptive Data Analysis Agent** (COMP7608B). It exists so that a new
task does not require re-reading the whole repository: read this file, then open only the
files it points to. The project spec is `CLAUDE.md`; the research proposal is
`proposal.markdown`; the course requirements are `project_requirement.markdown`. A Chinese
walkthrough for teammates is in `INTRODUCTION.md`.

Status as of 2026-09-20: the agent, tools, verification, revision, API and UI are implemented.
The evaluation subsystem (tasks, scoring, metrics, runner, baselines) is implemented but **has
not been run as an experiment**. Tests: `pytest` 271 passed, `vitest` 68 passed.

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
      | HTTP  POST /api/analyze
FastAPI backend (backend/api/)      thin: load dataset, build Agent, run, shape the response
      |
Agent (agent/)
   Agent.run  --> TaskUnderstander --> loop { ToolSelector -> ToolExecutor -> state update
                                              -> Verifier -> (Reviser) }  --> final answer check
      |
Tools (tools/)                      data_inspection | python_analysis | statistical_analysis | visualization
```

Hard rules from `CLAUDE.md` that shape the code: exactly four semantic tools; no fixed tool
sequence in the agent; the LLM makes the tool choice (code only validates it); verification is
executable, not "ask the LLM if it is right"; no task-specific logic; API keys only via env.

---

## 2. Repository map

| Path | Responsibility |
|---|---|
| `agent/core.py` | `Agent` + `AgentConfig`: the orchestration loop. Contains no selection/execution/verification logic. |
| `agent/state.py` | `AnalysisState` (working memory) and its record types. Pure bookkeeping, no LLM calls. |
| `agent/state_view.py` | Renders `AnalysisState` to the text a decision is made from (the prompt's state section). |
| `agent/state_update.py` | "Observation -> state update": data-quality findings from inspection output / verification failures. |
| `agent/selector.py` | `ToolSelector` (LLM-driven, guardrailed) and `FixedSequenceSelector` (baseline). |
| `agent/executor.py` | `ToolExecutor`: the only place a tool is called; validates args, times it, builds the LLM-facing `view`. |
| `agent/verifier.py` | Step-level verification strategies + `Verifier` (`verify`, `verify_final`). |
| `agent/answer_checks.py` | Final-answer checks: analysis support, numeric grounding. |
| `agent/numbers.py` | Extract/compare numbers in free text (rounding-aware). Used by grounding check and scoring. |
| `agent/revision.py` | `Reviser`: revision budget + strategy label. Does **not** choose the next tool. |
| `agent/understanding.py` | `TaskUnderstander`: one LLM call -> objective, expected output, hints. |
| `agent/llm.py` | `LLMInterface`, `DeepSeekLLM`, `OpenAICompatibleLLM`, `MockLLM`, `LLMUsage`, `build_llm_from_env`. |
| `agent/demo_llm.py` | `LLM_PROVIDER=demo`: deterministic rule-based stand-in for the model (UI trial only). |
| `agent/events.py` | `EventType`, `AgentEvent`: the internal event log. |
| `agent/trajectory.py` | Derives user-facing **steps** + `AnalysisState` snapshot from a finished run. |
| `tools/base.py` | `Tool`, `ToolSpec`, `ToolResult`, `ToolStatus`, `format_number`, `truncate`, `compact_json`. |
| `tools/registry.py` | `ToolRegistry` and `default_tools()` (the four tools). |
| `tools/data_inspection.py` | Schema, missing, duplicates, describe, data-quality report. |
| `tools/python_analysis.py` | Sandboxed pandas/numpy snippet execution. |
| `tools/statistical_analysis.py` | Welch t-test, Pearson, chi-square, mean CI (scipy). |
| `tools/visualization.py` | Histogram/bar/scatter/line/box -> PNG + numeric summary. |
| `backend/api/main.py` | FastAPI app: `/api/health`, `/api/analyze`, static `/artifacts`. |
| `backend/api/schemas.py` | Pydantic request/response models. |
| `backend/api/service.py` | `run_analysis`, `build_agent`, `load_dataset`; assembles the response. |
| `frontend/src/App.vue` | Page: form, task card, timeline, answer card, state panel. |
| `frontend/src/api.js` | `analyze`, `getHealth`, `artifactUrl` (`VITE_API_BASE`, default `http://localhost:8000`). |
| `frontend/src/components/StepTimeline.vue`, `StepCard.vue`, `AnalysisStatePanel.vue` | Collapsible step timeline and the separate Analysis State panel. |
| `frontend/src/format.js` | Display helpers (labels, icons, status, summaries). Formats only; never invents values. |
| `evaluation/tasks.py` | Task schema/loader for `data/tasks.json`. |
| `evaluation/scoring.py` | Judge an answer vs ground truth (`number`, `contains_all`, `manual`). |
| `evaluation/metrics.py` | `RunRecord` + the six metrics. |
| `evaluation/runner.py` | Loads `configs/experiment.json`, builds systems, runs systems x tasks x repeats. |
| `baselines/no_tools.py` | Baseline 1: LLM without tools. (Baselines 2/3 are `Agent` configurations.) |
| `configs/experiment.json` | Experiment definition: systems (baselines, 2x2 ablation, revision-off), seeds, limits. |
| `data/` | `sample.csv` (12 rows, bundled), `sales.csv` (early sample), `tasks.json` (19 tasks, **generated**). `dirty_sales.csv` is generated by a script and currently **absent** (see §12). |
| `scripts/` | `build_tasks.py` (writes `data/tasks.json`), `generate_dirty_dataset.py` (writes `data/dirty_sales.csv`), `run_eval.py` (experiment CLI), `setup.ps1`/`run.ps1`/`test.ps1`. |
| `tests/` | Backend tests; `tests/support/` holds test doubles + the frontend fixture generator. |
| `DECISIONS.md` | Open experimental-design decisions (D1-D9), each marked `DECISION[Dn]` in code. |
| `workrule.txt` | Work-efficiency rules for AI-assisted tasks (scope, token/time budget). |

Not system code: `explain.md`, `linshi.txt` (team notes), `README.md` (setup/usage).

---

## 3. Runtime workflow (call order)

`POST /api/analyze` -> `service.run_analysis(request)`:

1. `load_dataset` (`sample` = `data/sample.csv`, or `csv_text` uploaded by the frontend).
2. `build_agent`: `build_llm_from_env()` + `AgentConfig` (with request overrides) + `ToolRegistry`
   (visualization writes to `outputs/plots`).
3. `Agent.run(task, df)` -> `Agent._run`:
   1. Create `AnalysisState`; event `TASK_STARTED`.
   2. `_understand_task` -> `TaskUnderstander.understand` (1 LLM call, 2 attempts, explicit fallback
      to the raw task) -> sets `current_objective`, `expected_output`, `candidate_operations`;
      ambiguities go to `unresolved_questions`; event `TASK_UNDERSTOOD`.
   3. **Loop** `while step_count < max_steps` (default 8):
      1. `state.next_step()`.
      2. `selector.select(state)` -> `ToolSelector`: `build_prompt` (tool cards + `state_view`),
         `llm.complete_json`, `_parse_and_validate` (§5). Up to 2 attempts, then fallback to
         `data_inspection`. Returns `SelectorDecision`.
      3. `_absorb_decision`: model's `interpretation` -> previous `CompletedAction`; model-reported
         findings -> `state.findings` (`source="llm"`); `next_objective` -> `current_subtask`.
      4. Event `TOOL_SELECTED` (with candidates).
      5. If `action == "final_answer"` -> `_handle_final_answer` (step 6). Otherwise
         `record_tool_selection`, then `_execute_and_verify`:
         - `ToolExecutor.execute`: validate args -> `tool.run` -> `describe_result` (the `view`)
           -> `state.record_observation` (creates `Observation`, `CompletedAction`,
           `intermediate_results[step_N_tool]`). Events `TOOL_STARTED`, `TOOL_COMPLETED`.
         - `state_update.update_after_observation` -> new findings; event `STATE_UPDATED`.
         - If verification enabled: `Verifier.verify` -> `state.record_verification` (also stamps the
           `CompletedAction`); `update_after_verification` may add a finding; events
           `VERIFICATION_STARTED/COMPLETED`.
         - On FAIL and revision enabled: `_revise` -> `Reviser.decide` -> `state.record_revision`;
           event `REVISION_STARTED`. Control returns to step 1 of the loop; the failure is now in
           the state the next decision reads.
      6. `_handle_final_answer`: record the attempt; if verification enabled `Verifier.verify_final`
         (answer_support + answer_grounding). PASS -> accept, event `FINAL_RESULT`, return.
         FAIL -> `_revise`; if retry allowed the answer is recorded as rejected and the loop continues,
         otherwise it is returned anyway (flagged `verified=False`).
   4. Loop exhausted -> best-effort answer (`origin="max_steps"`, unverified).
4. `Agent.run` attaches the LLM usage delta to the state (`state.llm_usage`).
5. `service` builds `AnalyzeResponse`: legacy record lists (`state.to_log_dict()`), plus
   `build_trajectory`, `analysis_state_snapshot`, `final_answer_summary`.
6. Frontend: `api.analyze` -> `App.vue` -> `StepTimeline` -> `StepCard*` + `AnalysisStatePanel`.

Decision loop in one picture:

```
AnalysisState --state_view--> prompt --DeepSeek--> SelectorDecision --validate--> ToolExecutor
      ^                                                                              |
      |                                                                          Observation
      +------ state_update <------ Verifier (PASS/FAIL) <----------------------------+
                                        | FAIL -> Reviser (record, budget) -> back to prompt
```

---

## 4. Core data structures

**`AnalysisState`** (`agent/state.py`) is the agent's *working memory*. The LLM keeps nothing
between calls; each decision re-renders this object. Fields: `task`, `dataframe`, `dataset_info`,
`current_objective`, `expected_output`, `candidate_operations`, `current_subtask`,
`subtask_history`, `completed_actions: list[CompletedAction]`, `findings: list[DataQualityFinding]`,
`observations`, `tool_selections`, `verifications`, `revisions`, `answer_attempts`, `events`,
`intermediate_results`, `failures`, `unresolved_questions`, `step_count`, `revision_count`,
`final_answer`, `llm_usage`. Helpers: `record_*`, `set_subtask`, `annotate_last_action`,
`add_finding` (deduplicated), `failed_actions()`, `verification_status()`, `cost()`,
`to_log_dict()`, `summary_for_llm()` (delegates to `state_view`).

Records: `Observation` (raw `data`, `summary`, LLM-facing `view`), `ToolSelectionRecord`
(reason, candidates, scores, `next_objective`), `CompletedAction` (tool, arguments, subtask, status,
`result_view`, `verification`, `interpretation`; `.failed`), `DataQualityFinding`
(`kind`, `column`, `count`, `source` in {inspection, verification, llm}), `VerificationResult`
(`passed`, `method`, `reason`, `evidence`, `confidence`, `scope` in {step, final}), `RevisionRecord`,
`AnswerAttempt` (`answer`, `verified`, `accepted`, `origin` in {selector, max_steps}).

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

## 5. Dynamic tool selection (research-critical)

Implemented in `agent/selector.py::ToolSelector`. **The model chooses; code validates.** No code
scores, ranks or picks tools.

*Prompt* (`build_prompt`): system prompt `_SELECTION_SYSTEM_PROMPT` + user prompt =
tool cards (name, description, capabilities, input schema, required args, output, **static priors**
`prior_expected_reliability`/`prior_estimated_cost`) + `ORIGINAL TASK`, `OBJECTIVE`,
`EXPECTED OUTPUT`, `CURRENT SUBTASK`, `DATA-QUALITY FINDINGS`, `COMPLETED ACTIONS` (each with
arguments, status, verification, purpose, **result view**, interpretation), `FAILED OR REJECTED
ATTEMPTS`, `REJECTED FINAL ANSWER`, `FAILURES`, `VERIFICATION STATUS`, `LAST REVISION`,
`UNRESOLVED QUESTIONS`. Rendered by `state_view.render_state_for_llm`. Every completed action stays in
the prompt, each result capped at `MAX_OBSERVATION_DATA_CHARS = 800` (`agent/state.py`, DECISION D3).

*Model output contract* (JSON): `interpretation`, `next_objective`, `candidates[]` (one entry per tool:
`relevance`, `expected_reliability`, `estimated_cost`, `rationale`), `action` (`call_tool` |
`final_answer`), `selected_tool`, `arguments`, `confidence`, `reason`, optional
`data_quality_findings`. `final_answer` carries `final_answer` + `reason`. The legacy keys `tool` and
top-level scores are still accepted.

*Guardrails* (`_parse_and_validate`): tool exists in registry; required arguments present; an
**identical call that already failed** (error or failed verification) is rejected unless an action has
succeeded since (data may have changed); scores clamped to [0,1]; unknown/duplicate candidates dropped;
static priors attached to each candidate for later comparison. On violation the model is re-prompted with
the error (2 attempts), then falls back to `data_inspection` (explicit `guardrail fallback` reason).

*Baseline 2* (`FixedSequenceSelector`): replays `fixed_tool_sequence`; if `llm` and `registry` are given
the LLM fills **only the arguments** of tools that have required arguments
(`AgentConfig.fixed_fill_arguments_with_llm`, DECISION D1). Empty sequence -> `Agent` raises.

---

## 6. Tools

Contract (`tools/base.py`): `Tool.run(state, **kwargs) -> ToolResult` (must catch expected errors and
return `ToolStatus.ERROR`); `input_schema`; `required_arguments`; `capabilities`; static
`estimated_cost` / `expected_reliability` (priors); `describe_result(data, max_chars)` = the compact
text the LLM reads (never a raw DataFrame or image). All tools read `state.dataframe`.

| Tool | Does | Key arguments | Notes |
|---|---|---|---|
| `data_inspection` | Understand data state: `overview`, `schema`, `missing`, `duplicates`, `describe`, `quality`. Quality report flags missing values, whole-row duplicates, text columns holding numbers (`non_numeric_text`), outliers (3xIQR), negative values. | `aspect`, `columns` | Reports, never cleans. With `columns` set, duplicates are over those columns only and labelled `duplicates_in_columns` ("NOT whole-row"). |
| `python_analysis` | Filtering, cleaning, grouping, aggregation, numeric work via a pandas/numpy snippet assigning `result`. | `code` | Restricted builtins (no `print`); imports limited to numpy, pandas, scipy, math, statistics, itertools, collections; `df, pd, np, scipy, stats` preloaded. `df['x'] = ...` mutates the shared dataframe (persists); `df = df.dropna()` does not. |
| `statistical_analysis` | `ttest_ind` (Welch), `pearsonr`, `chi2_contingency`, `describe_ci`. | `test`, `columns`, `group_by`, `groups`, `confidence` | Runs on the **raw** `state.dataframe`: a text column (e.g. dirty `sales`) errors. |
| `visualization` | `histogram`, `bar`, `scatter`, `line`, `box` -> PNG in `outputs/plots` (served at `/artifacts`). | `kind`, `x`, `y`, `group_by` | Also returns the plotted numbers (bin counts, box stats + outliers, scatter r, line endpoints) so the LLM can "see" the plot. |

Do not add low-level tools (no `groupby`/`t-test` tools): the four-tool abstraction is itself a
research variable. New capabilities go inside an existing tool.

---

## 7. Verification and revision

*Step verification* (`agent/verifier.py`, `Verifier.verify`): every applicable strategy runs; the first
failure determines `method`/`reason`.
- `ExecutionStatusStrategy`: tool returned an error.
- `NumericConstraintStrategy`: `r` in [-1,1], `p_value` in [0,1], finite numbers.
- `RecomputationStrategy`: independent recomputation for `pearsonr` and `describe_ci` (mean).
- `SuspiciousOutputStrategy` (python): `None`/NaN/empty results, NaN in a series.
- `DuplicateSensitivityStrategy` (python): re-runs the snippet on deduplicated data; FAIL if the result
  changes and the code does not call `drop_duplicates` (DECISION D4).
Coverage gaps: `ttest_ind`, `chi2_contingency`, inspection and visualization outputs are only checked
for errors/ranges.

*Final-answer verification* (`Verifier.verify_final`, `agent/answer_checks.py`):
`AnalysisSupportCheck` (a successful tool run exists; the latest step is not an unresolved failure) and
`NumericGroundingCheck` (every stated number must appear in the task or a tool input/output up to
rounding; exempt: integers <= 10, 0.1/0.05/0.01/0.001/0.0001, 90/95/99 %). Disable checks with
`AgentConfig.disabled_verification_checks`.

*Revision* (`agent/revision.py`): `Reviser.decide` allows a retry while `revision_count < max_revisions`
(default 2), else `give_up`; it labels the strategy from the failing method
(`retry_with_corrected_arguments`, `try_alternate_tool_or_recompute`, `revisit_assumption`,
`recompute_with_data_cleaning`, `gather_supporting_evidence`, `recompute_unsupported_values`). It never
picks the next tool: the selector re-decides from the state that now contains the failure. The
revision budget is global to the run, not per failure.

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
`LLM_PROVIDER` selects the provider (`deepseek` | `demo` | `mock`; default `mock`). `.env` is loaded by
`backend/api/main.py`; real env vars win over `.env`. Nothing is hard-coded.

---

## 9. API contract

- `GET /api/health` -> `{status, llm_provider}`.
- `POST /api/analyze` body `{task, dataset:{kind:"sample"|"csv_text", csv_text?}, config?}`. `config` may
  override `max_steps, max_revisions, tool_selection_mode, fixed_tool_sequence, verification_enabled,
  revision_enabled` (other `AgentConfig` fields are not exposed).
- Response (`AnalyzeResponse`): legacy lists (`tool_selections, observations, verifications, revisions,
  events, failures, unresolved_questions, artifacts`), plus `answer`, `trajectory[]`, `analysis_state`,
  `cost`. Plot URLs are `/artifacts/<file>.png`. No API keys, prompts or raw dataframe are returned.
- Errors: 400 for bad input (`ValueError`), 500 for unexpected agent failures.
- One-shot response; no streaming (the event log is shaped so SSE/WebSocket can be added later).

---

## 10. Frontend

Vue 3 + Vite, no state library. `App.vue` holds form state and the response, and renders, in order:
task card (with run summary), `StepTimeline`, answer card, `AnalysisStatePanel`. `StepTimeline` owns
which cards are expanded (all collapsed by default; expand/collapse all). `StepCard` is controlled
(`expanded` prop, `toggle` event) and renders sections only for data the step actually has: objective,
selected tool + decision + metrics, candidate table (model estimates next to static priors), arguments,
observation (view, error, model interpretation, plots), state update (new findings), verification,
revision, status, internal events. `AnalysisStatePanel` shows the working memory separately and states
that it is not the step log. Component tests use fixtures in `frontend/src/__fixtures__/`, generated from
the **real** backend by `tests/support/frontend_fixture.py`; `tests/test_trajectory_api.py` fails if they
drift from the API. Commands: `npm run dev`, `npm test`, `npm run build` (in `frontend/`).

---

## 11. Evaluation subsystem (built, not yet run)

- `data/tasks.json`: 19 tasks on `dirty_sales.csv` (categories: data_exploration 4, aggregation 5,
  statistical_analysis 4, visualization 3, multi_step 3). **Generated** by `scripts/build_tasks.py`: ground
  truth is computed in code (independent of the agent's tools) and cross-checked against stdlib `csv` in
  tests. Each task records `valid_tools`, `data_quality_conditions`, and a `naive_answer` (what computing
  on the data as given would return). Edit the script, not the JSON.
- `evaluation/scoring.py`: `number` (tolerance + rounding), `contains_all`, `manual` (not auto-judged).
- `evaluation/metrics.py`: task success, result accuracy, recovery rate (first answer wrong -> final right),
  verification effectiveness (detection + false-alarm), tool-selection appropriateness (selected in
  `valid_tools`; coarse), efficiency (steps, tool calls, LLM calls, tokens, latency, cost per correct answer).
- `evaluation/runner.py` + `configs/experiment.json`: systems `no_tools`, `fixed_no_verification`,
  `dynamic_no_verification`, `fixed_verification`, `dynamic_verification_no_revision`, `full_system`.
  `fixed_tool_sequence` is `null` on purpose (DECISION D1): fixed systems refuse to run until set.
- `scripts/run_eval.py` writes `outputs/eval/<timestamp>/` and refuses `LLM_PROVIDER=mock`.

---

## 12. Configuration, data and known issues

Environment (`.env`, see `.env.example`): `LLM_PROVIDER`, `DEEPSEEK_*`, `LLM_*`. Experiment settings live
in `configs/experiment.json`, not in code. Open design decisions: `DECISIONS.md`.

Known issues / limitations (verified unless noted):
1. **Tools do not compose on dirty data.** `statistical_analysis` reads the raw dataframe, so a cleaned
   frame from `python_analysis` cannot be handed to it; the real model says so in its candidate
   rationale and often does the test inside `python_analysis` instead. A shared "working dataframe" is
   the natural fix (needs a design decision).
2. `python_analysis` mutation semantics are inconsistent (see §6).
3. Verification coverage is narrow (see §7); the duplicate check is a heuristic.
4. Prompt size grows with steps (all actions retained, D3).
5. Model-reported scores, interpretations and `llm` findings are unverified self-reports (source-labelled).
6. The repeat-failure guard blocks only byte-identical retries.
7. Only the final `AnalysisState` is exported, not a snapshot after every step.
8. Real-model runs vary between repeats even at temperature 0; experiments need repeats.
9. **`data/dirty_sales.csv` is currently missing** from the working tree. Regenerate deterministically with
   `python scripts/generate_dirty_dataset.py`; `tests/test_observation_views.py`,
   `tests/test_state_evolution.py`, `tests/test_trajectory.py`, `tests/test_dynamic_selection_tasks.py`,
   `tests/test_tasks_file.py`, `tests/support/frontend_fixture.py` and `data/tasks.json` depend on it.

---

## 13. Extension points

| To change | Edit |
|---|---|
| What the model sees each step | `agent/state_view.py` (+ `MAX_OBSERVATION_DATA_CHARS` in `agent/state.py`) |
| How the model is told to choose | `_SELECTION_SYSTEM_PROMPT` and `build_prompt` in `agent/selector.py` |
| Selection guardrails | `_parse_and_validate`, `_repeats_failed_action` in `agent/selector.py` |
| A tool's behaviour / output shown to the LLM | the tool file + its `describe_result` |
| A new verification check | subclass `VerificationStrategy` in `agent/verifier.py` and add to `Verifier.__init__` (final answers: `agent/answer_checks.py`) |
| Revision behaviour | `agent/revision.py` (labels/budget); real recovery comes from what the state shows the model |
| What is extracted into findings | `agent/state_update.py` |
| Loop, ablation switches, termination | `agent/core.py` (`AgentConfig`) |
| What the UI shows per step | `agent/trajectory.py` (data) + `frontend/src/components/StepCard.vue` (view) |
| New evaluation tasks | `scripts/build_tasks.py` then run it; ground truth from code |
| A new metric | `evaluation/metrics.py` |
| New LLM provider | implement `LLMInterface`; register in `build_llm_from_env` |

After changing the API shape, regenerate fixtures: `python -m tests.support.frontend_fixture`.

---

## 14. Testing map

Backend (`pytest`, ~9 s): `test_agent_core`, `test_final_answer_loop`, `test_understanding` (loop);
`test_selector`, `test_selector_candidates`, `test_fixed_selector_arguments` (selection);
`test_dynamic_selection_tasks` (T06/T09/T17/T19 with a prompt-reactive test double: proves results reach
the next decision, tool choice changes after errors, failed verification triggers revision, no task-specific
code); `test_state`, `test_state_evolution`, `test_state_visibility`, `test_observation_views` (state and
tool views); `test_verifier`, `test_verifier_data_quality`, `test_answer_checks`, `test_numbers`,
`test_revision`; `test_tools`, `test_registry`, `test_executor`; `test_trajectory`, `test_trajectory_api`,
`test_api`; `test_evaluation_*`, `test_tasks_file`; `test_llm`, `test_demo_llm`.
Frontend (`npm test`): `format`, `StepCard`, `StepTimeline`, `AnalysisStatePanel`, `App`.
Test doubles: `tests/support/reactive_llm.py` (decides only from the prompt),
`tests/support/frontend_fixture.py`. No test needs a real API key.
