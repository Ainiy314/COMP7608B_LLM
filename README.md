# Adaptive Data Analysis Agent

Research prototype studying whether dynamic tool selection, agent-chosen
verification, and a pre-answer review improve LLM-based data-analysis
agents. Final design (round 5, tag `freeze-v5`): [`docs/design/ARCHITECTURE.md`](docs/design/ARCHITECTURE.md)
and [`docs/design/RELIABILITY.md`](docs/design/RELIABILITY.md); team documents
start at [`docs/README.md`](docs/README.md).

```
Vue Frontend (frontend/)
      | HTTP
FastAPI Backend (backend/)
      |
Agent Core (agent/)
  AnalysisState, ToolSelector, ToolExecutor, Verifier, Reviser
      |
ToolRegistry -> DataInspectionTool, PythonAnalysisTool, SQLAnalysisTool,
                StatisticalAnalysisTool, VisualizationTool,
                VerificationTool (systems with verification only)  (tools/)
```

The frontend never contains agent reasoning -- it submits tasks, lets you
pick a dataset, and renders what the backend returns: a collapsible **step
timeline** (per step: the decision and why, every candidate tool's
evaluation, the arguments, the observation, how the analysis state
changed, verification, revision, plots) and a separate collapsible
**Analysis State** panel. Nothing in the UI is mocked; see
"Step trajectory vs. Analysis State" below.

## Quick start (Windows)

### 1. First-time setup

第一步，将根目录中的.env.example,改为.env，然后填入真实的API(发群里了)
API不能上传到git里面哦，不过不小心传了也没啥。

第一次运行，打开终端先输入这个
```powershell
.\setup.bat
```
每次启动输出这个
After the initial setup, run:
```powershell
.\run.bat
```

`setup.bat` creates the Python virtual environment, installs Python and
frontend dependencies, and creates `.env` from `.env.example` if missing.
`run.bat` starts the backend at http://localhost:8000 and the frontend at
http://localhost:5173.

By default `LLM_PROVIDER=mock`, so this works **with no API key**: the
agent runs a fixed demo trajectory (inspect the dataset, then a canned
answer) so you can exercise the whole pipeline -- API, event log, UI --
before wiring up a real model.

### Using DeepSeek for real analysis

1. Get a DeepSeek API key.
2. In `.env`, set:
   ```
   LLM_PROVIDER=deepseek
   DEEPSEEK_API_KEY=sk-...
   DEEPSEEK_MODEL=deepseek-chat
   ```
3. Restart the backend (`run.bat`, or just the backend half -- see
   `scripts/run.ps1`).

The architecture never hard-codes a provider: `agent/llm.py` defines
`LLMInterface`, with `DeepSeekLLM` (reusing the OpenAI-compatible client,
since DeepSeek's API is OpenAI-compatible), `OpenAICompatibleLLM` for
other providers, and `MockLLM` for tests/offline dev. Swapping providers
never touches agent logic.

## Manual setup

```
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env

cd frontend
npm install
```

## Running things individually

```
# Backend only
.venv\Scripts\python -m uvicorn backend.api.main:app --reload --port 8000

# Frontend only (in frontend/)
npm run dev

# Tests
.venv\Scripts\python -m pytest
# or: scripts\test.ps1
cd frontend && npm test        # Vue component tests (vitest + jsdom)
cd frontend && npm run build   # production build
```

## Layout

* `agent/` -- the research core:
  * `state.py` -- `AnalysisState` (task, dataset info, observations,
    tool selections, verifications, revisions, event log) with JSON-safe
    serialization for the API/frontend/reproducibility logs.
  * `llm.py` -- `LLMInterface`, `DeepSeekLLM`, `OpenAICompatibleLLM`,
    `MockLLM`, and `build_llm_from_env()`.
  * `selector.py` -- `ToolSelector`: the LLM reads the current analysis
    state, interprets the latest result, evaluates *every* candidate tool
    (relevance / reliability / cost / rationale) and selects one; code only
    validates (tool exists, required arguments present, a failed action is
    not repeated unchanged) and never scores or picks tools. Also
    `FixedSequenceSelector` (for Baseline 2 / ablations).
  * `state_view.py` -- renders `AnalysisState` as the text every decision
    is made from: task, objective, subtask, data-quality findings, completed
    actions with their results, failed attempts, verification status.
  * `state_update.py` -- the "Observation -> Analysis State Update" step:
    data-quality findings extracted from inspection output and from
    data-quality verification failures.
  * `executor.py` -- `ToolExecutor`: the single place a tool is actually
    called, with argument validation, latency capture, and a safety net
    around unexpected exceptions.
  * `verifier.py` -- `Verifier` + executable verification strategies
    (execution status, numeric-range/NaN constraints, independent
    recomputation, suspicious-output detection, duplicate-sensitivity
    re-run) -- never just "ask the LLM if it's right".
  * `answer_checks.py` -- final-answer verification: the answer must rest
    on a successful tool run, and every number it states must appear in a
    tool output (`numbers.py` does the extraction/rounding-aware match).
    A rejected answer sends the agent back to tool selection.
  * `understanding.py` -- `TaskUnderstander`: one LLM call that restates
    the objective and expected output; hints only, not a tool plan.
  * `revision.py` -- `Reviser`: two separate budgets (`max_tool_error_retries`
    for tool errors, `max_revisions` for check results), hands control
    back to `ToolSelector` rather than picking the next tool itself.
  * `core.py` -- `Agent`: orchestrates the loop only; no selection,
    execution, or verification logic lives here.
  * `events.py` -- `AgentEvent`/`EventType`, the real-time-ready event
    log stored on `AnalysisState.events` (a future WebSocket/SSE endpoint
    can just forward these; no agent redesign needed).
* `tools/` -- the six tools and `ToolRegistry`/`ToolSpec`. Each
  tool defines `describe_result()`, the compact form of its output that the
  LLM reads (scalars in full, series/dataframes as previews, plots as their
  underlying numbers) -- never a raw DataFrame or image.
* `backend/api/` -- FastAPI app (`main.py`), Pydantic schemas
  (`schemas.py`), and request-handling logic (`service.py`, kept out of
  the routes).
* `frontend/` -- Vue 3 + Vite debugging UI.
* `baselines/` -- Baseline 1 (`no_tools.py`); Baselines 2/3 are `Agent`
  configurations.
* `evaluation/` -- task schema (`tasks.py`), answer scoring, metrics and
  the experiment runner. `configs/experiment_v5.json` defines the final
  (round-5) systems and is what the web UI offers (override with the
  `EXPERIMENT_CONFIG` environment variable); `configs/experiment_v4.json` is
  round 4; `configs/experiment.json` is the
  round-2 (formal-v2) configuration and the runner's default;
  `python scripts/run_eval.py --config <file> --out <dir>` runs them.
* `docs/design/ARCHITECTURE.md` section 8 -- the experimental-design decisions (`DECISION[Dn]` in the code).
* `docs/` -- project documents (team plan, report and slides drafts, design
  notes, course materials); start from `docs/README.md`.
* `tests/` -- unit + integration tests; none require a real API key.
* `scripts/` -- `setup.ps1`, `run.ps1`, `test.ps1` (wrapped by the root
  `setup.bat`/`run.bat`).

## Tools

`tools/registry.py` registers five analysis tools; systems with verification
(rounds 4-5) also get `verification`, a tool the agent chooses to collect evidence
about an earlier result. Each tool's `name`/`description`/`input_schema`/cost/reliability come
from `tools/base.py`'s `ToolSpec` and are what the LLM sees when
`ToolSelector` (`agent/selector.py`) makes a dynamic-selection decision.

| Tool (`name`) | File | Semantic responsibility | Required args | Key options | cost / reliability priors |
|---|---|---|---|---|---|
| `data_inspection` | `tools/data_inspection.py` | Schema, dtypes, missing values, duplicates, descriptive stats, data-quality report | *(none)* | `aspect`: `overview` \| `schema` \| `missing` \| `duplicates` \| `describe` \| `quality`; optional `columns` subset | 0.1 / 0.98 |
| `python_analysis` | `tools/python_analysis.py` | General tabular computation: filter / group / aggregate / transform / clean | `code` | Arbitrary pandas/numpy snippet run against `df`, must assign to `result`; assigning `df` replaces the working dataset for later steps | 0.35 / 0.85 |
| `sql_analysis` | `tools/sql_analysis.py` | Read-only SQL over the working dataset (table `data`): aggregation, grouping, filtering, ranking | `query` | One `SELECT` (or `WITH ... SELECT`). No statistical functions. | 0.2 / 0.9 |
| `statistical_analysis` | `tools/statistical_analysis.py` | Statistical tests, correlation, confidence intervals | `test`, `columns` | `test`: `ttest_ind` \| `pearsonr` \| `chi2_contingency` \| `describe_ci`; `confidence` (for `describe_ci`) | 0.3 / 0.95 |
| `visualization` | `tools/visualization.py` | Plots that support reasoning: distributions, group comparisons, trends | `kind`, `x` | `kind`: `histogram` \| `bar` \| `scatter` \| `line` \| `box`; optional `y`, `group_by` | 0.4 / 0.9 |
| `verification` | `tools/verification.py` | Evidence about an earlier result; never changes the data, never decides which result is right | `mode` | `sensitivity` (re-run a step under `drop_duplicates` / `exclude_outliers` / `drop_missing` / `drop_non_numeric` / `keep_range`), `range_check` (`column`, `low`, `high`), `recompute` (another `tool` + `arguments`, compared with `step`) | 0.2 / 0.95 |

`estimated_cost`/`expected_reliability` are hand-set priors, not learned
or measured at runtime -- they're decision factors handed to the LLM
alongside the current `AnalysisState`.

### Adding a tool

Add a class in `tools/`, register it in `tools/registry.py::default_tools`
and in `backend/api/service.py::_build_tool_registry`, give it a label and
icon in `frontend/src/format.js`, and add its name to the test doubles'
tool list. The number of tools is a design choice, not a fixed rule. The
project's guidance is still to prefer widening an existing tool's arguments
when the new capability fits it (a new `test` on `statistical_analysis`, a
new `kind` on `visualization`).

## API

* `GET /api/health` -- `{"status": "ok", "llm_provider": "mock"}`.
* `POST /api/analyze` -- body:
  ```json
  {
    "task": "Is there a significant difference in sales between departments?",
    "dataset": {"kind": "sample"},
    "config": {"verification_enabled": true}
  }
  ```
  `dataset.kind` is `"sample"` (bundled `data/sample.csv`) or
  `"csv_text"` (paste/`csv_text` a file's contents -- the frontend reads
  an uploaded file client-side and sends its text, so the backend never
  needs multipart upload handling). `config` is optional and overrides
  `AgentConfig` defaults (useful for the fixed/dynamic and
  verification-on/off ablations from CLAUDE.md section 15).

  The response is the full completed run. Besides the record lists
  (`tool_selections`, `observations`, `verifications`, `revisions`, the
  ordered `events`, ...), which are kept for existing clients, it has:

  * `answer` -- the returned answer text, the outcome of its checks
    (`pass`, `pass_disclosed`, `unstable`, `failure`, `unable_to_check`,
    `unchecked`; passing the checks is not the same as being correct), how
    many candidate answers were rejected first, and `provenance`: the source
    steps the model declared, the ones the system verified against the steps'
    output, and (when nothing was declared) the ones it only inferred.
  * `trajectory` -- the run as user-understandable **steps**, in order
    (step 0 is task understanding). See below.
  * `analysis_state` -- the agent's working memory at the end of the run.
  * `cost` -- steps, tool calls, and LLM calls/tokens/latency.

  Plot URLs are under `/artifacts/...`. The response never contains API
  keys, the prompts sent to the model, or the raw dataframe. This is
  HTTP-only for now (CLAUDE.md: HTTP first, streaming later); the event
  log is already shaped so a WebSocket/SSE endpoint can be added without
  redesigning the agent.

## Step trajectory vs. Analysis State

Two different things describe a run, and the code and the UI keep them apart.

**`AnalysisState` (`agent/state.py`) is the agent's working memory.** It is
what every next decision is made *from*: the objective and current subtask,
data-quality findings, completed actions with the results they returned,
failed actions, verification status. The LLM keeps nothing between calls.
Before each decision the backend renders the state to text
(`agent/state_view.py`) into the prompt; DeepSeek answers with the next
action; the executor runs it; the observation is folded back into the state
(`agent/state_update.py`); and the loop repeats:

```
AnalysisState -> state_view.py -> prompt -> DeepSeek -> next action
      ^                                                      |
      |                                                      v
 state update  <-  observation  <-  ToolExecutor  <-  selected tool + arguments
```

**The step trajectory (`agent/trajectory.py`) is the execution record**: what
the agent did, in order. It is *derived* from the state's existing records
and the internal event log after the run; it is not a second logging system
and holds no state. Internal events are aggregated into steps a person can
follow. One step = one agent decision and its consequences:

| `step_type` | contains |
|---|---|
| `task_understanding` (step 0) | the task, the understood objective, expected output |
| `tool_action` | `selection` (chosen tool, reason, confidence, the model's evaluation of **every** candidate tool next to the static priors), `arguments`, `observation` (status, the compact result the model read, error, the model's own interpretation, plot URLs, latency), `state_update` (new findings, what was recorded), `verification`, `revision` |
| `final_answer` | the `answer`, its `verification`, and a `revision` if it was rejected. A rejected answer is a step of its own, followed by the steps the agent took next |

`status` is one of `completed`, `failed` (tool error), `verification_failed`
(tool ran, result failed a check), `rejected` (final answer not returned),
`accepted_with_warning`. Each step also carries its internal `events` in the
vocabulary `tool_selection`, `tool_execution`, `observation`,
`state_update`, `verification`, `revision`, `final_answer`.

Only what really happened is shown: a fixed-policy run has no candidate
evaluation, so the UI shows none. The trajectory follows the agent's actual
decisions -- a simple task may be Inspection -> Final Answer; there is no
fixed tool pipeline. `tests/support/frontend_fixture.py` generates the
frontend's test fixtures from the real backend code path, and
`tests/test_trajectory_api.py` fails if they drift from the API.

## Research scope

Out of scope: MCP, RAG, fine-tuning, long-term memory across runs,
packaging/deployment. Multi-agent collaboration exists only as an optional
second role (an independent reviewer, `agent/reviewer.py`, off by default).
