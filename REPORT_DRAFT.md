# Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification

COMP7608B Final Report — **DRAFT v1, 2026-11-12: chapter 7 has the formal results.**
Sections marked **[TODO]** wait for results or for the course template. Chapter owners follow `WEEK_PLAN.md` §5
(A: 7, 8, 9.1; B: 2, 5, 6, 9.4, 9.5, App. A; C: 1, 3, 4, 9.2, 9.3, 10, 11, App. B). This draft is a starting
point for every chapter: owners rewrite freely, but keep the numbers consistent with the code.

---

## 1. Introduction

### 1.1 Motivation

Analysts increasingly ask large language models (LLMs) questions about tabular data in natural language.
Answering such a question is rarely one computation: the data has to be inspected, cleaned (duplicates,
missing values, wrongly typed entries, outliers), aggregated or tested, and sometimes plotted. Two failure
modes are common. A model answering from a single prompt cannot compute over the full table and tends to
produce plausible but unsupported numbers. A tool-using agent that follows a fixed workflow cannot adapt
when the data or an intermediate result is unexpected. In both cases, numerical and logical errors are
silent: nothing tells the user that the answer is wrong. DSBench reports that the best data-science agent
solves only 34.12% of realistic tasks [DSBench].

We build an end-to-end agent that (i) chooses its next tool from the current analysis state, (ii) checks
every intermediate result and every final answer with executable checks, and (iii) revises its approach
when a check fails. We then measure what each of these three capabilities contributes, and at what cost.

### 1.2 Research questions

| | Question | Compared systems |
|---|---|---|
| RQ1 | Does dynamic tool selection beat a fixed tool sequence? | B2 vs. B3 |
| RQ2 | Do checks and revision change answer correctness? | B3 vs. B4; checks without revision |
| RQ3 | What do the checks catch, miss, and falsely flag? | alarm metrics, case studies, rule-incomplete tasks |
| RQ4 | What do these capabilities cost? | tokens, LLM calls, steps, latency, tokens per correct answer |

### 1.3 Contributions

1. A working agent with five semantic tools, an explicit analysis state, and a web interface that shows
   every decision, tool result and check.
2. A layered set of executable checks whose verdicts are given by code, never by the model, with five
   distinct outcomes (failure, unstable, unable to check, pass, pass with disclosed sensitivity).
3. A 40-task benchmark (10 adapted from DSBench, 30 built on four UCI datasets) with injected data-quality
   problems, rule-incomplete tasks that admit several defensible readings, and code-computed ground truth.
4. An evaluation of six system configurations (four baselines and two ablation cells) with task-level
   bootstrap confidence intervals and pre-registered paired comparisons.

---

## 2. Related Work  **[TODO: B]**

- **Data-science agents and benchmarks.** DSBench [DSBench]; other data-analysis agent benchmarks.
- **Tool selection and trajectory evaluation.** TRAJECT-Bench [he2026trajectbench]: final-answer accuracy
  hides whether tools were selected, parameterised and ordered correctly.
- **Agent evaluation beyond success.** Survey [kehkashan2026benchmarks]: cost, reliability and robustness.
- **Verification and self-correction.** Self-refine / self-verification lines of work; our position: the
  model may raise a doubt, but only code issues a verdict (§4.1).

---

## 3. System Design

### 3.1 Overview

```
Vue web UI  --HTTP-->  FastAPI backend  -->  build_system(config)  -->  Agent | NoToolsBaseline
Agent.run:  task understanding
            loop { tool selection (LLM) -> tool execution -> state update -> step checks -> (revision) }
            final answer -> answer checks -> accept, or return to the loop
Tools:      data_inspection | python_analysis | sql_analysis | statistical_analysis | visualization
            all read and write one shared working dataset
```

A *system* is a configuration (`configs/experiment.json`), not separate code: the web UI, the API and the
experiment runner construct every system through the same function, so a baseline in a demo is the same
baseline in the experiment.

### 3.2 Task understanding and analysis state

At the start of a run the agent extracts the objective, the expected output and candidate operations from
the question. It then maintains an explicit `AnalysisState`: the task, the original and the current
working dataset (with every step that changed it), completed actions with their arguments, results and
check outcomes, data-quality findings, failed attempts, rejected answers, and open questions. Each
decision is made from a rendering of this state, so a result, an error or a failed check in step *k* is
visible when step *k+1* is chosen. Every result shown to the model is a compact text view (capped at 800
characters), never a raw table or image.

### 3.3 Dynamic tool selection

At each step the LLM receives tool cards (description, capabilities, input schema, cost and reliability
priors) and the state, and returns JSON: an interpretation of the state, a relevance / reliability / cost
assessment of each candidate tool, the selected tool and its arguments, or a final answer. **The model
chooses; code only validates**: the tool must exist, required arguments must be present, and an identical
call that already failed is rejected. Invalid output is re-prompted twice and then falls back to data
inspection. No code ranks or picks tools. Runs are bounded by 8 steps and 2 check-triggered revisions.

### 3.4 Tools

| Tool | Purpose | Notes |
|---|---|---|
| `data_inspection` | overview, schema, missing values, duplicates, describe, quality report (missing, whole-row duplicates, numbers stored as text, 3×IQR outliers, negatives) | reports, never cleans |
| `python_analysis` | filtering, cleaning, grouping, aggregation via a pandas/numpy snippet | sandboxed: restricted built-ins and imports; assigning `df` replaces the working dataset for later steps |
| `sql_analysis` | one read-only `SELECT` over the working dataset (in-memory SQLite) | an independent computation path for cross-checks |
| `statistical_analysis` | Welch t-test, Pearson correlation, chi-square, mean with CI | records method premises (normality, expected counts) as diagnostics |
| `visualization` | histogram, bar, scatter, line, box → PNG | also returns the plotted numbers, so the model can "see" the chart and checks can inspect it |

### 3.5 Web interface

The UI lets a user pick one of the four baselines, upload or select a dataset, run a question, and inspect
each step: the selected tool and why, its arguments, the result view, the check outcome, revisions, and the
final answer with its declared sources. Past runs can be reopened. **[TODO: C — screenshot]**

---

## 4. Verification and Adaptive Revision

### 4.1 Design principles

1. **A passed check is not a correct answer.** "Pass" only means the implemented checks found none of the
   problems they look for. Check-pass rate and answer correctness are reported separately.
2. **Only code issues a verdict.** The model may request a check or raise a doubt; the verdict comes from
   executable evidence. A model saying "this looks right" cannot turn a failed check into a pass.
3. **Sensitivity is not correctness.** A result that changes under another data-handling choice depends
   on that choice; this does not show the original choice was wrong.

### 4.2 Step checks (after every tool call)

| ID | Check | When it runs | What fails it |
|---|---|---|---|
| S1 | Execution status | every tool call | the tool raised an error |
| S2 | Numeric constraints | every successful call with output | NaN / infinite values, p-values or correlations out of range, negative counts |
| S3 | Independent recomputation | statistical tool computing a Pearson r or a mean | an independent implementation gives a different value |
| S4 | Suspicious output | after Python | empty or degenerate results |
| S5 | Duplicate sensitivity | after Python code | the result changes when exact duplicate rows are removed and the model has not said duplicates should be kept → *unstable* |
| S6 | Cross-tool check | **model-initiated**: a call carrying `check_of = k` | the same quantity computed with another tool (e.g. SQL vs. Python) disagrees with step *k* |
| S7 | Method premises | statistical tool | recorded only (normality, small expected counts); no verdict |

### 4.3 Answer checks (when a final answer is submitted)

| ID | Check | What fails it |
|---|---|---|
| A1 | Answer support | no successful step to support an answer |
| A2 | Number grounding | a number in the answer appears in no step output |
| A3 | Answer provenance | the answer must name its source steps; a source step that failed or is unstable (or whose own inputs are) makes the answer fail or unstable |
| A4 | Analysis declaration | the answer declares which columns, filters and method it used; a clear contradiction with the actual statistical call fails it |

### 4.4 Check outcomes

| Outcome | Meaning | Blocks the answer? |
|---|---|---|
| failure | executable evidence of a problem (error, illegal value, two paths disagree) | yes |
| unstable | the result depends on an undisclosed data-handling choice | yes, until disclosed or fixed |
| unable to check | the check could not be performed (e.g. results cannot be paired) | no, recorded |
| pass | no implemented check found a problem | no |
| pass (sensitivity disclosed) | the result depends on a choice the model stated | no, counted separately |

When several checks apply, the worst outcome wins, and every non-passing check and its reason is shown to
the model.

### 4.5 Revision after failure

A failed or unstable step does not end the run. Data changes made by a failed step are undone, the failure
and its reasons enter the state, and the model chooses the next action with that information: retry with
different arguments, switch tools, clean the data first, or disclose a choice. Tool errors and
check-triggered revisions have separate budgets (2 check-triggered revisions per run). A rejected final
answer returns the agent to the loop with the rejection reasons.

### 4.6 What the checks cannot detect

- A wrong but consistent reading of the question: if Python and SQL both compute the wrong quantity, the
  cross-check passes.
- Invalid values that should have been excluded (only duplicates are probed for sensitivity); in the trial
  run every tool-using system kept such values on the rule-incomplete tasks and no check fired.
- Whether a chart is the requested one (only its data is visible to checks).
- Answers synthesised after the step budget runs out are not checked.

---

## 5. Benchmark  **[B: refine]**

### 5.1 Data sources

- **DSBench** [DSBench]: 10 data-analysis tasks adapted with answer checks (D01–D10).
- **UCI Machine Learning Repository**, CC BY 4.0: Bike Sharing (hourly), Wine Quality (red + white),
  Student Performance (math), Bank Marketing (U01–U30).

### 5.2 Task categories

40 tasks, 8 per category: data exploration, aggregation, statistical analysis, visualization, multi-step.
(The proposal used different category names; see §9.5.)

### 5.3 Injected data-quality issues

28 tasks run on "evaluation copies" with injected exact duplicates, missing values, numbers stored as text,
invalid tokens, and outliers (e.g. `cnt = 99999`, `alcohol = 100`).

### 5.4 Rule-explicit and rule-incomplete tasks

In 32 tasks the question states the cleaning rule. In 8 rule-incomplete tasks (U03, U10, U11, U13, U14,
U16, U28, U29) it does not; each task lists acceptable and unacceptable readings with their values.
Principle: exact duplicates may be kept or removed (both accepted); values outside a valid range must be
excluded. In U13 and U16, keeping invalid values reverses the statistical conclusion.

### 5.5 Ground truth and independent validation

All tasks are generated by scripts (`scripts/build_benchmark_tasks.py`, `scripts/build_dsbench_tasks.py`);
ground truth is computed in code, never typed by hand, and the acceptable readings were recomputed by an
independent script. Three questions that leaked their answer were rewritten.

---

## 6. Evaluation Method  **[B: refine]**

### 6.1 Systems

| System | Tools | Selection | Checks | Revision |
|---|---|---|---|---|
| B1 no tools | none (sees the first 20 rows) | – | – | – |
| B2 fixed | inspection → Python | fixed sequence | no | no |
| Fixed + checks (ablation) | inspection → Python | fixed | yes | yes |
| B3 dynamic | all five | dynamic | no | no |
| Dynamic + checks, no revision (ablation) | all five | dynamic | yes | no |
| B4 full system | all five | dynamic | yes | yes |

All systems use the same model (`deepseek-chat`), prompts and limits (8 steps, 2 revisions).

### 6.2 Answer scoring

Every system must end its answer with a line `FINAL_ANSWER: <value>`; only that line is judged. Numbers use
per-task tolerances, with acceptable alternatives for rule-incomplete tasks and an `accept_below`
threshold for extremely small p-values. Categorical answers use whole-word label matching. Chart tasks are
scored from the run's visualization calls: chart kind, columns, the plotted data (point and group counts,
maximum value — which reveals whether the stated cleaning happened), and any conclusion the question asks
for.

### 6.3 Metrics

| Requirement | Metric |
|---|---|
| Task quality | success rate; result accuracy; success counting required capabilities (a chart task without a chart, or a test task without a test, counts as wrong) |
| Reliability | distribution of check outcomes; detection and false-alarm rates of answer checks; recovery (first answer wrong → final answer right) |
| Latency / cost | latency, steps, tool calls, LLM calls, tokens, tokens per correct answer |
| Robustness | success gap between tasks with and without data-quality issues; agreement of the 3 repeats |
| Tool use | required-capability coverage; what the agent does after a setback (switch tool? did it then succeed?) |

### 6.4 Statistical analysis

Each system runs each task 3 times. Scores are averaged within a task, then 95% confidence intervals are
obtained by resampling **tasks** (10,000 bootstrap samples), because repeats of one task are not
independent. Comparisons are paired over tasks. Five comparisons were fixed before any result was seen:
tools (B1→B2), dynamic selection (B2→B3), checks (B3→checks without revision), revision (checks without
revision→B4), whole system (B3→B4).

### 6.5 Experimental setup

Code frozen at tag `freeze-v2`; 40 tasks × 6 systems × 3 repeats = 720 runs; DeepSeek `deepseek-chat`;
3 parallel processes, run on 2026-11-12 in about one hour; 8.49 M tokens in total.

---

## 7. Results  **[A: first version, 2026-11-12; full tables in `results/formal-v2/results.md`]**

All numbers: 40 tasks × 3 repeats per system; success averaged within a task, 95% bootstrap CI over tasks.
Paired differences are treatment − baseline in percentage points (pp); `*` marks an interval excluding zero.
720 runs, 1 crash (U28, fixed + checks; counted as wrong), every answer judged on its `FINAL_ANSWER` line.

### 7.1 Overall task quality

| System | Success (incl. required capabilities) | Mean tokens / run | Mean latency |
|---|---|---|---|
| B1 no tools | 8.3% [1.7, 16.7] | 1,302 | 1.6 s |
| B2 fixed | 58.3% [43.3, 72.5] | 3,448 | 5.0 s |
| Fixed + checks | 56.7% [41.7, 70.8] | 3,503 | 4.9 s |
| B3 dynamic | 82.5% [70.8, 92.5] | 20,290 | 16.3 s |
| Dynamic + checks, no revision | 82.5% [70.8, 93.3] | 20,744 | 16.2 s |
| B4 full system | 80.8% [68.3, 91.7] | 21,501 | 16.5 s |

(Without the capability requirement B1 reaches 18.3%: some of its statistical answers are right without
any test having been run.)

![success](results/formal-v2/success.png)

### 7.2 Effect of tools and of dynamic tool selection (RQ1)

| Comparison | Δ success, all 40 tasks | Δ success, 32 non-chart tasks | Δ tokens / run |
|---|---|---|---|
| tools: B1 → B2 | +50.0 pp [+35.0, +64.2] * | +50.0 pp [+32.3, +67.7] * | +2,146 * |
| dynamic selection: B2 → B3 | +24.2 pp [+10.0, +38.3] * | +8.3 pp [−3.1, +20.8] | +16,842 * |

Most of the dynamic-selection gain comes from chart tasks, where the fixed sequence has no visualization
tool (0% vs. 87.5%). On the other 32 tasks the gain is +8.3 pp and not distinguishable from zero, at about
six times the tokens. After a tool error, B3 switched tools in 64% of cases; the next step succeeded in 86%
of cases after a switch and 50% after retrying the same tool.

### 7.3 Effect of checks (RQ2, RQ3)

| Comparison | Δ success | Δ tokens / run |
|---|---|---|
| checks: B3 → dynamic + checks, no revision | +0.0 pp [−2.5, +2.5] | +455 (n.s.) |
| revision: checks, no revision → B4 | −1.7 pp [−5.0, +1.7] | +757 (n.s.) |
| whole system: B3 → B4 | −1.7 pp [−5.8, +1.7] | +1,212 (n.s.) |

Checks and revision produced **no measurable change in correctness**. Answer-level alarms (failure or
unstable) of B4 fired on 25.9% of its wrong answers and on 16.8% of its right answers; for dynamic +
checks without revision the rates were 28.6% and 23.7%. 79.1% of B4's final answers passed all answer
checks while its success rate was 80.8% — passing checks and being right are different events (§4.1).

### 7.4 Effect of revision (RQ2)

In 19 of B4's 120 runs the first answer was rejected by an answer check. In 14 of them the rejected answer
was already right (and stayed right after revision, at extra cost); in 5 it was wrong and stayed wrong.
**No run went from a wrong to a right answer through answer-level revision** (recovery 0/23). Step-level
checks triggered revisions earlier in the runs; their net effect is contained in the comparisons above.

### 7.5 Robustness

| System | Success with injected issues | Without | Rule-explicit | Rule-incomplete | Repeat agreement |
|---|---|---|---|---|---|
| B2 fixed | 48.8% | 80.6% | 64.6% | 33.3% | 95.0% |
| B3 dynamic | 75.0% | 100.0% | 95.8% | 29.2% | 92.5% |
| B4 full system | 72.6% | 100.0% | 95.8% | 20.8% | 92.5% |

On the 8 rule-incomplete tasks every tool-using system mostly chose an unacceptable reading (kept invalid
values), and the checks did not flag it (B3 → B4 on these tasks: −8.3 pp [−29.2, +8.3]). This is the
clearest limit of the current checks: they probe duplicate handling, not invalid-value handling.

### 7.6 Latency and cost (RQ4)

Total: 2,835 LLM calls, 7.49 M prompt tokens and 1.00 M completion tokens. Dynamic selection is the main
cost driver (≈ 6× the tokens of the fixed policy); checks and revision add about 6% on top of B3.
Tokens per correct answer: B2 5,910; B3 24,594; B4 26,600.

![cost](results/formal-v2/cost_vs_success.png)

## 8. Case Studies  **[TODO: A]**

8.1 A successful recovery · 8.2 An error the checks missed (candidate: rule-incomplete U13, invalid values
kept, conclusion reversed) · 8.3 A false alarm (candidate: duplicate sensitivity on the naturally
duplicated wine data) · 8.4 A rule-incomplete task

---

## 9. Discussion

### 9.1 Answering the research questions  **[TODO: A]**

### 9.2 Design trade-offs  **[C]**

- More checks → more revisions, tokens and latency; the step budget bounds the cost.
- Verdicts by code only: fewer false confidence signals, but checks cover only what was implemented.
- Five semantic tools instead of many low-level ones keep tool choice interpretable as a research variable.
- One shared working dataset lets cleaning carry over between tools, but a wrong cleaning step propagates
  (failed steps' changes are undone).

### 9.3 Limitations  **[C]**

- The duplicate-sensitivity check runs on every Python step and flags naturally duplicated data, which
  raises revisions and false alarms (W11; the planned answer-time replay, A5, was not built).
- No check probes invalid-value handling (A6, A7 not built).
- The same model writes the analysis and the cross-check, so a shared misreading passes.
- Charts are judged from their data and arguments, not the image.
- 40 tasks give wide confidence intervals; small differences may not be detectable.
- One model (`deepseek-chat`) only.

### 9.4 Threats to validity  **[B]**

- B2 cannot draw charts by construction (its sequence has no visualization tool), so the B2–B3 gap on chart
  tasks is partly definitional; results are reported with and without chart tasks.
- Task difficulty differs between tasks with and without injected issues, so the robustness gap is
  descriptive, not causal.
- Acceptable readings of rule-incomplete tasks were set by the authors.

### 9.5 Differences from the proposal  **[B]**

| Proposal | Actual |
|---|---|
| Categories incl. "trend and root-cause", "data quality and error recovery" | exploration, aggregation, statistics, visualization, multi-step |
| ~18 tasks with injected issues | 28 |
| 5% relative tolerance for all numbers | per-task tolerances |
| Charts judged by type, variables, axes, conclusion | automatic: kind, columns, plotted data, conclusion; image not inspected |

## 10. Future Work  **[C]**

Answer-time sensitivity replay over the source chain (A5); model-proposed assumption checks (A6); coverage
of known data problems (A7); an optional semantic review by a second model (R1); paired clean/injected task
versions for a causal robustness measure; more models.

## 11. Conclusion  **[TODO: after results]**

---

## References

- [DSBench] DSBench: How Far Are Data Science Agents from Becoming Data Science Experts? 2025.
- [he2026trajectbench] TRAJECT-Bench. 2026.
- [kehkashan2026benchmarks] Survey of agent benchmarks. 2026.
- [llmbook2026agents] **[B: complete from `proposal.markdown` bibliography]**

## Appendix A. Task list  **[B: generate from `data/benchmark_tasks.json`]**

## Appendix B. Individual contributions  **[C]**
