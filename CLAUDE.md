# Adaptive Data Analysis Agent

## 1. Project Overview

This repository implements the COMP7608B Large Language Models final
project:

**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result
Verification**

This is a one-month university research project.

The project investigates whether an LLM-based data-analysis agent can
improve:

* task accuracy;
* robustness;
* recovery from intermediate errors;
* verification effectiveness;
* efficiency;

through:

1. dynamic tool selection;
2. evolving analysis state;
3. intermediate observation;
4. explicit result verification;
5. adaptive revision after verification failures.

The system must demonstrate genuine agentic behavior.

It must NOT be reduced to:

```text
User Task → One LLM Prompt → Final Answer
```

and must NOT rely on a hard-coded sequence such as:

```text
Inspection → Python → Statistics → Visualization
```

The agent must make decisions based on the current analysis state and
previous observations.

---

# 2. Research Question

The primary research question is:

> Can dynamic tool selection, result verification, and adaptive
> revision improve the accuracy, robustness, and efficiency of
> LLM-based data-analysis agents?

The implementation must make it possible to experimentally isolate the
contribution of:

1. dynamic vs. fixed tool selection;
2. verification vs. no verification;
3. adaptive revision vs. no adaptive revision.

The system architecture must therefore remain experimentally
controllable.

---

# 3. Alignment with the Project Proposal

The implementation must follow the experimental design described in the
project proposal.

The proposal evaluates the agent using a task-level paradigm inspired
by DSBench.

The experimental task collection should cover:

* data exploration;
* aggregation;
* statistical analysis;
* visualization;
* multi-step reasoning;
* controlled data-quality/error conditions.

Each evaluation task should conceptually consist of:

```text
Dataset
+
User Question
+
Ground-truth Answer / Analytical Conclusion
+
Task Metadata
```

The implementation must therefore distinguish between:

### Dataset

The actual tabular data.

### Task

The analytical question given to the agent.

### Ground Truth

The objectively verifiable expected result or analytical conclusion.

### Task Metadata

Information useful for evaluation, such as:

* task category;
* expected result type;
* possible valid tools;
* data-quality conditions;
* verification requirements;
* difficulty;
* whether the task is multi-step.

Do NOT treat the CSV file alone as the complete benchmark.

---

# 4. Experimental Dataset

## 4.1 Dataset Philosophy

The project should use:

1. a subset of suitable existing benchmark-style tasks where
   practical; and
2. self-constructed tasks based on public tabular datasets.

The self-constructed tasks should contain controlled conditions that
allow evaluation of error detection and recovery.

Relevant controlled issues include:

* missing values;
* duplicate rows;
* outliers;
* incorrect intermediate assumptions;
* other explicitly documented data-quality problems where useful.

These issues must be intentional, reproducible, and documented.

Do NOT inject random corruption without recording the expected ground
truth.

---

## 4.2 Recommended Repository Structure

Use a structure similar to:

```text
data/
├── final_test_dataset.csv
├── generate_dataset.py
├── dataset_description.md
└── tasks.json
```

The exact filenames may change if there is a better reason, but the
conceptual separation should remain.

### `final_test_dataset.csv`

The main fixed dataset used for development and demonstration.

### `generate_dataset.py`

If synthetic modifications are applied, this script should reproduce
the dataset deterministically.

### `dataset_description.md`

Documents:

* dataset source;
* schema;
* columns;
* number of rows;
* intended analytical use;
* injected issues;
* generation procedure;
* limitations.

### `tasks.json`

Contains the evaluation task set and ground truth.

Example conceptual structure:

```json
{
  "task_id": "T01",
  "category": "data_exploration",
  "question": "Identify missing values and duplicate rows.",
  "ground_truth": {},
  "valid_tools": ["data_inspection"]
}
```

The exact schema should be designed to support the evaluation module.

---

# 5. Experimental Task Categories

The task collection must cover at least:

## 5.1 Data Exploration

Examples:

* inspect schema;
* identify missing values;
* identify duplicate rows;
* detect outliers;
* summarize distributions;
* identify suspicious columns.

Primary tool:

```text
Data Inspection Tool
```

---

## 5.2 Aggregation and Numerical Analysis

Examples:

* total;
* mean;
* median;
* group-by;
* ranking;
* percentage change;
* comparisons between categories;
* trend calculations.

Primary tool:

```text
Python Analysis Tool
```

---

## 5.3 Statistical Analysis

Examples:

* correlation;
* hypothesis testing;
* significance testing;
* confidence intervals;
* comparison between groups.

Primary tool:

```text
Statistical Analysis Tool
```

---

## 5.4 Visualization

Examples:

* time-series trends;
* group comparisons;
* distributions;
* relationships between variables;
* visual identification of anomalies.

Primary tool:

```text
Visualization Tool
```

---

## 5.5 Multi-step Reasoning

At least several tasks should require multiple analytical stages.

For example:

```text
Inspect data
→ identify relevant variables
→ calculate aggregates
→ perform statistical analysis
→ visualize evidence
→ verify conclusions
```

However, the above is an example of a valid trajectory, NOT a required
fixed sequence.

The agent must decide its actual next action dynamically.

---

# 6. Four Semantic Analysis Tools

The system should expose exactly four primary semantic analysis tools.

## 6.1 Data Inspection Tool

Responsibilities:

* inspect dataset schema;
* inspect column names;
* inspect data types;
* detect missing values;
* detect duplicates;
* calculate descriptive statistics;
* identify basic data-quality issues;
* support outlier detection where appropriate.

Possible implementation libraries:

* pandas;
* numpy.

The LLM selects this semantic tool rather than individual pandas
functions.

---

## 6.2 Python Analysis Tool

Responsibilities:

* general tabular computation;
* filtering;
* grouping;
* aggregation;
* transformation;
* numerical calculations;
* general data manipulation.

Possible implementation libraries:

* pandas;
* numpy.

---

## 6.3 Statistical Analysis Tool

Responsibilities:

* statistical tests;
* correlation analysis;
* hypothesis testing;
* confidence intervals;
* other appropriate statistical computations.

Possible implementation library:

* scipy.

---

## 6.4 Visualization Tool

Responsibilities:

* generate appropriate plots;
* inspect distributions;
* compare groups;
* analyze trends;
* support analytical reasoning.

Possible implementation library:

* matplotlib.

---

# 7. Tool Abstraction Principle

Do NOT expose individual low-level library operations as separate
LLM-facing tools.

Do NOT create separate tools for:

```text
pandas.groupby
numpy.mean
numpy.std
scipy.ttest
matplotlib.bar
matplotlib.plot
```

Instead expose exactly these semantic interfaces:

```text
Data Inspection
Python Analysis
Statistical Analysis
Visualization
```

The underlying libraries are implementation details.

This abstraction is important because tool selection itself is a
research component.

---

# 8. Tool Registry

`ToolRegistry` is NOT itself one of the four analytical tools.

It is an infrastructure component responsible for:

* registering tools;
* storing tool metadata;
* exposing tool specifications;
* retrieving candidate tools;
* describing capabilities;
* providing information required by the selector.

Each tool specification should contain structured metadata such as:

* name;
* description;
* capabilities;
* required arguments;
* output description;
* estimated cost;
* expected reliability.

Hand-defined reliability/cost values are implementation priors, not
experimental ground truth.

Do not present these priors as measured performance.

---

# 9. Analysis State

The agent must maintain an explicit evolving `AnalysisState`.

It should contain information such as:

* original task;
* dataset information;
* current objective/subtask;
* previous observations;
* intermediate results;
* selected tools;
* tool execution results;
* failures;
* verification results;
* unresolved questions;
* revision history;
* relevant context for future decisions.

The state must be updated after:

```text
Tool Execution
Observation
Verification
Revision
```

The next tool-selection decision must be able to depend on the
current state.

`AnalysisState` is an internal state representation.

It is NOT required to appear as a separate workflow stage in the
user-facing diagram.

---

# 10. Core Agent Workflow

The conceptual workflow is:

```text
Task
  ↓
Task Understanding
  ↓
Dynamic Tool Selection
  ↓
Tool Execution
  ↓
Observation
  ↓
Verification
  ↓
PASS → Final Answer

FAIL
  ↓
Adaptive Revision
  ↓
Dynamic Tool Selection
  ↓
Tool Execution
  ↓
Observation
  ↓
Verification
```

For multi-step tasks, the agent may perform multiple decision cycles.

The actual trajectory must be determined by the agent's decisions.

---

# 11. Dynamic Tool Selection

Dynamic tool selection is one of the main research contributions.

At each action-selection point, the agent should select among the four
semantic tools according to the current analysis state.

Relevant decision factors include:

* task relevance;
* current subtask;
* expected reliability;
* estimated execution cost;
* compatibility with the current state;
* previous observations;
* previous failures;
* unresolved questions;
* required output type.

Conceptually:

```text
Current Analysis State
        ↓
Candidate Tools
        ↓
Evaluate Candidates
        ↓
Select Next Tool
```

The system should preserve structured information about the decision.

For each selection event, record where possible:

* current objective;
* candidate tools;
* candidate relevance;
* expected reliability;
* estimated cost;
* selected tool;
* selection reason;
* confidence;
* previous relevant observations;
* previous failures.

The selector may use an LLM to make the decision, but the system must
maintain deterministic guardrails for:

* invalid tool names;
* malformed structured outputs;
* missing required arguments;
* impossible actions;
* repeated failures;
* maximum trajectory length.

Do NOT hard-code a fixed tool sequence.

Different tasks should be capable of producing different trajectories.

---

# 12. Tool Selection Appropriateness

The evaluation must NOT assume that exactly one tool is correct.

Multiple tools may be valid for the same subtask.

Therefore, tool selection appropriateness should evaluate whether the
selected tool is reasonable given:

```text
task
+
current analysis state
+
available candidate tools
+
observations
```

A task may have:

```text
valid_tools = [Python Analysis, Statistical Analysis]
```

rather than a single mandatory tool.

The evaluation implementation should support multiple acceptable
tools.

---

# 13. Tool Execution and Observation

After selecting a tool:

1. execute the tool;
2. capture tool inputs;
3. capture tool outputs;
4. capture execution status;
5. measure execution latency where practical;
6. convert the result into a structured observation;
7. update `AnalysisState`;
8. determine whether another action is required.

Tool failures must be explicitly represented.

Never silently ignore failures.

The complete trajectory must be available for later evaluation.

---

# 14. Verification

Verification is a core component of the proposed system.

Verification should NOT simply ask the LLM:

```text
"Is this result correct?"
```

Whenever possible, verification should rely on executable or
independently checkable procedures.

Possible verification mechanisms include:

* recomputing numerical results;
* checking arithmetic consistency;
* checking intermediate/final consistency;
* validating known constraints;
* comparing independent computation methods;
* checking execution status;
* checking whether a conclusion is supported by intermediate results;
* detecting obvious statistical or numerical inconsistencies.

The verifier should produce structured information such as:

```text
status:
    PASS | FAIL

reason:
    ...

evidence:
    ...

metadata:
    ...
```

Verification should affect subsequent agent behavior.

---

# 15. Adaptive Revision

If verification fails, the agent must not simply return the current
answer.

It should enter an adaptive revision process.

Depending on the failure, the agent may:

* retry with corrected parameters;
* select another tool;
* recompute an intermediate result;
* revisit an earlier assumption;
* perform additional analysis;
* perform additional verification.

After revision:

```text
Revision
   ↓
Dynamic Tool Selection
```

The revision mechanism must NOT contain a hidden duplicate planning
system that bypasses the main selector.

The revision decision and its cause must be recorded.

Use an explicit maximum number of revisions/actions to prevent infinite
loops.

---

# 16. LLM Abstraction

LLM access must be isolated behind a clean interface.

The LLM may be used for:

* task understanding;
* tool selection;
* interpretation of observations;
* deciding whether additional action is required;
* revision reasoning;
* final answer generation.

Do not hard-code API keys.

Use environment variables.

The architecture should allow model providers to be replaced without
rewriting the agent core.

Current development may use DeepSeek as the primary LLM provider.

Maintain a provider abstraction and a mock LLM for testing.

---

# 17. Experimental Baselines

The evaluation must support the following four systems.

## Baseline 1 — LLM without external tools

The model directly generates an answer without executing external
data-analysis tools.

---

## Baseline 2 — Fixed tool-use agent

The agent uses external tools according to a predefined tool-selection
policy.

Its tool choices do not adapt to intermediate observations.

The fixed policy must be documented and deterministic.

---

## Baseline 3 — Dynamic tool-use without verification

The agent dynamically selects tools based on the current state and
observations.

However, it does not perform explicit result verification.

---

## Proposed Adaptive Agent

The full system includes:

* dynamic tool selection;
* evolving analysis state;
* observation;
* explicit verification;
* adaptive revision.

Do not accidentally allow baseline systems to use capabilities that
belong to the proposed system.

The evaluation configuration should make each capability independently
switchable.

---

# 18. Evaluation Metrics

The implementation must support the metrics specified in the proposal.

## Primary Metrics

### Task Success Rate

Proportion of tasks for which the agent produces a correct final
answer.

### Result Accuracy

Numerical or analytical accuracy compared with ground truth.

### Recovery Rate

Proportion of initially failed or incorrect analysis trajectories that
are successfully corrected through verification and adaptive revision.

---

## Process Metrics

### Tool Selection Appropriateness

Whether selected tools are suitable for the current subtask and
analysis state.

Multiple valid tools must be supported.

### Efficiency

Measure where practical:

* number of tool calls;
* number of reasoning/action steps;
* latency;
* token usage;
* other relevant execution costs.

### Verification Effectiveness

Proportion of incorrect intermediate or final results correctly
detected by the verification process.

The trajectory log must contain enough information to calculate these
metrics.

---

# 19. Ablation Study

The system must support the proposal's 2×2 ablation:

```text
                         Verification
                       No          Yes
                 ┌──────────┬──────────┐
Fixed Selection  │    A     │    B     │
                 ├──────────┼──────────┤
Dynamic Selection│    C     │    D     │
                 └──────────┴──────────┘
```

The implementation must allow these capabilities to be configured
independently.

The four configurations conceptually correspond to:

1. fixed + no verification;
2. fixed + verification;
3. dynamic + no verification;
4. dynamic + verification.

Additionally evaluate:

```text
Full system
vs.
Adaptive revision disabled
```

This isolates the contribution of the verification–revision loop.

Do NOT implement the ablation as separate duplicated agent code.

Use configuration switches where practical.

---

# 20. Evaluation Data and Ground Truth

Every benchmark task should provide enough information to determine
whether the final result is correct.

Ground truth may include:

* exact numerical values;
* acceptable numerical tolerance;
* categorical answer;
* statistical conclusion;
* expected relationship;
* expected data-quality finding;
* acceptable alternative conclusions.

For numerical results, define tolerances rather than requiring
unnecessarily exact floating-point equality.

For analytical conclusions, use structured evaluation where practical.

Ground truth must NOT be generated by the same agent being evaluated.

---

# 21. Trajectory Logging

Every agent run should produce a structured trajectory.

At minimum record:

```text
task
dataset
task understanding
analysis state transitions
tool-selection decisions
candidate tools
selected tools
tool inputs
tool outputs
observations
verification results
revision decisions
final answer
latency
tool-call count
token usage where available
termination reason
```

The trajectory should be serializable to JSON or another structured
format suitable for offline evaluation.

Do not rely only on human-readable frontend logs.

---

# 22. Frontend Requirements

The frontend is primarily for:

* interaction;
* trajectory inspection;
* debugging;
* demonstration.

It must NOT contain the core research logic.

The frontend should make the agentic process understandable.

For each dynamic selection event, show:

```text
DYNAMIC TOOL SELECTION

Current objective

Candidate tools
- relevance
- expected reliability
- estimated cost

Selected tool

Selection reason

Confidence
```

The selected tool should be visually distinguished.

The trajectory should clearly distinguish:

```text
Task Understanding
Dynamic Tool Selection
Tool Execution
Observation
Verification
Revision
Final Answer
```

For multi-step tasks, the user should be able to see repeated:

```text
Selection → Execution → Observation → Verification
```

and, when applicable:

```text
Verification FAIL
→ Revision
→ Selection
```

---

# 23. Frontend Animation

Lightweight animation may be used to visualize agent progress.

Animations should emphasize actual agent decisions rather than become
purely decorative.

Possible animations:

* dynamic tool-selection card appearing;
* candidate tool evaluation;
* selected-tool highlight;
* tool execution progress;
* observation reveal;
* verification PASS/FAIL transition;
* revision transition back to tool selection.

Use Vue 3 and CSS where practical.

Avoid introducing a large UI framework solely for animation.

Support:

```css
@media (prefers-reduced-motion: reduce)
```

When reduced motion is enabled, animations should become minimal or
instant while preserving all information and functionality.

Do NOT fake dynamic behavior with frontend-only scripted animations.

The frontend must visualize actual backend trajectory events.

---

# 24. Real-Time Interaction

The architecture should remain compatible with future WebSocket/SSE
streaming of trajectory events.

However, real-time streaming is NOT a current research requirement.

Do not introduce WebSocket/SSE infrastructure unless it provides a
clear benefit.

The initial implementation may return a completed structured
trajectory over HTTP and render it sequentially in the frontend.

The backend should nevertheless use structured events so streaming can
be added later without redesigning the agent architecture.

---

# 25. Recommended Architecture

Maintain clear separation:

```text
Vue 3 Frontend
        │
        │ HTTP
        ▼
FastAPI Backend
        │
        ▼
Agent Core
 ├── AnalysisState
 ├── Task Understanding
 ├── ToolSelector
 ├── ToolExecutor
 ├── Verifier
 ├── Revision
 └── Event / Trajectory Logging
        │
        ▼
ToolRegistry
 ├── Data Inspection
 ├── Python Analysis
 ├── Statistical Analysis
 └── Visualization

Evaluation
 ├── Task Runner
 ├── Ground Truth Evaluator
 ├── Metrics
 └── Trajectory Analysis

Baselines
 ├── No Tool
 ├── Fixed Tool
 └── Dynamic No Verification
```

Do not collapse the architecture into a single monolithic agent file.

---

# 26. Reproducibility

The project must support reproducible experiments.

Use:

* deterministic random seeds where applicable;
* explicit experiment configurations;
* documented datasets;
* documented task definitions;
* structured trajectory logs;
* versioned code;
* environment configuration;
* separate experimental configuration from implementation code.

API keys must never be committed.

---

# 27. Testing Requirements

Every major component must be unit-testable.

At minimum test:

### Tools

* valid execution;
* invalid arguments;
* failure handling.

### Tool Registry

* registration;
* lookup;
* metadata.

### Selector

* valid decisions;
* invalid LLM output;
* unknown tools;
* missing arguments;
* fallback behavior;
* candidate evaluation.

### State

* state updates;
* observation recording;
* verification recording;
* revision history.

### Verifier

* correct result;
* incorrect result;
* execution failure;
* numerical consistency.

### Revision

* verification failure triggers revision;
* revision returns to selector;
* maximum revision limit.

### Evaluation

* ground-truth comparison;
* numerical tolerance;
* metric calculation.

### API

* request validation;
* trajectory serialization;
* dataset loading.

Existing tests must continue to pass after modifications.

---

# 28. Engineering Principles

Prefer:

* Python type hints;
* dataclasses or appropriate typed structures;
* modular components;
* structured outputs;
* explicit interfaces;
* explicit error handling;
* unit-testable components;
* reproducible experiments.

Avoid:

* giant monolithic files;
* hard-coded tool sequences;
* hidden state;
* silent error recovery;
* hard-coded API keys;
* unnecessary abstractions;
* unnecessary infrastructure.

---

# 29. Scope Constraints

This is a one-month university research project.

Do NOT introduce unnecessary complexity such as:

* multi-agent systems;
* RAG;
* fine-tuning;
* long-term memory;
* unnecessary databases;
* unnecessary cloud infrastructure;
* unnecessary deployment infrastructure;
* MCP unless a concrete technical requirement emerges.

The project should remain focused on:

**Dynamic Tool Selection + Verification + Adaptive Revision**

The goal is not to build a general-purpose autonomous data scientist.

The goal is to build a controlled research system that can be
experimentally evaluated.

---

# 30. Development Philosophy

Implement incrementally.

Before modifying an existing component:

1. inspect the current repository;
2. inspect the relevant modules;
3. understand dependencies;
4. preserve working behavior;
5. implement the smallest clean change;
6. add or update tests;
7. run the tests;
8. verify integration.

Do NOT rewrite working components unnecessarily.

When multiple architectural choices are possible, prefer the simplest
design that:

1. preserves the research question;
2. supports the proposal's evaluation plan;
3. allows controlled ablations;
4. produces inspectable trajectories;
5. remains practical within the one-month project timeline.

---

# 31. Current Implementation Status

The current project already contains the following major components:

```text
agent/
    core.py
    state.py
    events.py
    llm.py
    selector.py
    executor.py
    verifier.py
    revision.py

tools/
    base.py
    registry.py
    data_inspection.py
    python_analysis.py
    statistical_analysis.py
    visualization.py

backend/api/
    main.py
    schemas.py
    service.py

frontend/
    Vue 3 + Vite

baselines/
evaluation/
tests/
scripts/
```

Existing functionality must be inspected before modification.

Do not assume that a requested feature does not already exist.

---

# 32. Current LLM Configuration

The project currently supports a provider abstraction.

Development configuration may use:

```text
LLM_PROVIDER=deepseek
```

with appropriate environment variables.

A mock provider should remain available for tests and development
without API usage.

Never expose API keys in source code, README files, frontend code, test
fixtures, or Git history.

---

# 33. Definition of Genuine Agentic Behavior

The final system is considered agentic only if the trajectory can
demonstrate that the agent:

1. understands the task;
2. selects an action/tool;
3. executes the action;
4. observes the result;
5. updates its state;
6. determines what to do next;
7. verifies results;
8. detects failures when present;
9. revises its strategy when necessary;
10. eventually terminates with a final answer.

A predefined sequence of tools is NOT sufficient.

A frontend animation pretending that the agent is making decisions is
NOT sufficient.

A single LLM response containing a proposed sequence of actions is NOT
sufficient.

The actual backend execution trajectory must contain the decisions and
observations.

---

# 34. Definition of a Successful Final System

A successful implementation should allow the research team to run a
task set and obtain:

```text
Dataset
+
Task
      ↓
Agent
      ↓
Dynamic trajectory
      ↓
Tool executions
      ↓
Observations
      ↓
Verification
      ↓
Revision when necessary
      ↓
Final answer
      ↓
Ground-truth evaluation
      ↓
Metrics
```

The same task set should then be executable under:

```text
Baseline 1
Baseline 2
Baseline 3
Proposed System
```

and under the planned ablation configurations.

The resulting trajectories and metrics should be sufficient to support
the claims made in the project proposal.

---

# 35. Priority Order

When implementation decisions conflict, prioritize:

1. **Experimental validity**
2. **Faithfulness to the proposal**
3. **Genuine dynamic agent behavior**
4. **Verifiable results**
5. **Reproducibility**
6. **Clear trajectory logging**
7. **Testability**
8. **Frontend usability**
9. **Visual polish**
10. **Additional features**

Do not sacrifice experimental controllability merely to make the demo
look more impressive.

---

# 36. Final Instruction to Claude Code

You are working on a research project, not merely a software demo.

Before implementing a feature, ask:

> Does this feature help us answer the research question or support the
> evaluation plan?

When adding a feature:

* inspect the current implementation first;
* preserve existing functionality;
* avoid unnecessary rewrites;
* implement structured and testable behavior;
* ensure the behavior can be evaluated experimentally;
* run tests after changes;
* report what was changed and what was verified.

If a requested implementation conflicts with the project proposal,
prioritize the proposal and explicitly identify the conflict before
making a major architectural change.

The final objective is:

**A reproducible, experimentally controllable Adaptive Data Analysis
Agent that dynamically selects semantic analysis tools based on an
evolving analysis state, verifies intermediate/final results, and
adaptively revises its strategy when verification fails.**
