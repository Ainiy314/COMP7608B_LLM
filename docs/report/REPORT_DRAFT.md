# Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification

COMP7608B Final Report — **DRAFT v1, 2026-11-12: chapter 7 has the formal results.**
Sections marked **[TODO]** wait for results or for the course template. Chapter owners follow `docs/team/WEEK_PLAN.md` §5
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
solves only 34.12% of realistic tasks [Jing2025DSBench].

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

## 2. Related Work  **[drafted by A; B to check every citation against the source and complete the three proposal references]**

### 2.1 Data-science agents and benchmarks

Research and data-analysis agents plan an investigation, execute multi-step analysis and verify results
before reporting [llmbook2026agents]. Early work showed that letting a language model write and execute
code, rather than compute in text, makes numerical reasoning more reliable: PAL [Gao2023PAL] and Program of
Thoughts [Chen2023PoT] delegate computation to an interpreter. DS-1000 [Lai2023DS1000] evaluates data-science
code generation with pandas, NumPy and other libraries by executing the generated code against tests.

Agent benchmarks then moved from single code snippets to multi-step analysis of real tables.
InfiAgent-DABench [Hu2024DABench] poses closed-form questions over CSV files and asks agents to answer in a
prescribed format so that answers can be matched automatically. DA-Code [Huang2024DACode] evaluates agentic
data-science code generation in an executable environment. DSBench [Jing2025DSBench] collects 466 data-analysis
and 74 data-modelling tasks from realistic sources and reports that the best agent it evaluated solved only
34.12% of the data-analysis tasks. On the system side, Data Interpreter [Hong2024DataInterpreter] plans data-science
workflows as task graphs and refines them during execution.

Our benchmark borrows from this line in two ways: 10 of our 40 tasks are adapted from DSBench, and, like
InfiAgent-DABench, every system must end with a machine-readable `FINAL_ANSWER` line. It differs in what it
controls. We inject known data-quality problems into public tables and write rule-incomplete questions, so
that we can ask not only whether an answer is right but whether the agent noticed and handled the problem.

### 2.2 Tool use, tool selection and trajectory evaluation

ReAct [Yao2023ReAct] interleaves reasoning steps with actions in an environment, the loop our agent also
follows. Toolformer [Schick2023Toolformer] trains a model to decide when and how to call tools; ToolLLM
[Qin2024ToolLLM] scales tool use to thousands of real APIs. AgentBench [Liu2024AgentBench] evaluates models as
agents across several interactive environments. These works establish that the choice of the next tool is
itself a decision the model can make; they do not isolate how much that decision is worth against a fixed
workflow on the same tasks, which is our RQ1.

Final-answer accuracy alone hides whether tools were selected, parameterised and ordered correctly
[he2026trajectbench]. Agent evaluation should also account for cost, reliability and robustness
[kehkashan2026benchmarks]. Kapoor et al. [Kapoor2024Agents] argue that agents should be compared on accuracy
and cost jointly, because more elaborate agents are often not better than simple baselines once cost is
taken into account. We follow these recommendations: every system is a configuration of the same framework,
cost is reported next to accuracy for each system, and tool use is judged from recorded evidence (required
capabilities, behaviour after a setback) rather than from tool names alone, because a fixed policy's tools can
all be "valid" for a task without being sufficient.

### 2.3 Verification and self-correction

A large body of work lets a model critique and revise its own output. Self-Refine [Madaan2023SelfRefine]
iterates generation, self-feedback and refinement; Reflexion [Shinn2023Reflexion] stores verbal reflections on
failures to guide later attempts; Chain-of-Verification [Dhuliawala2024CoVe] has the model plan and answer
verification questions before revising. CRITIC [Gou2024CRITIC] instead grounds critique in external tools such
as a code interpreter or search engine.

Whether such self-correction actually helps is contested. Huang et al. [Huang2024CannotSelfCorrect] find that,
without external feedback, intrinsic self-correction does not reliably improve reasoning and can make it
worse. A critical survey [Kamoi2024SelfCorrection] concludes that self-correction works mainly when reliable
external feedback is available. Our design takes this position seriously: the model may request a check or
raise a doubt, but every verdict comes from executable code (recomputation, cross-tool comparison, range
checks, provenance of every number), never from the model's opinion of its own answer.

Our results add evidence from the data-analysis setting. Even with executable, external checks, verification
did not change answer correctness (§7.3): the checks reliably detect *inconsistent* computation, but the
dominant error was a *consistent* computation under a wrong reading of the data — a case where two
independent tools agree and no external signal exists. This suggests that, for data analysis, the useful
external feedback is not a second computation but a check of the data-handling choices themselves.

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

- **DSBench** [Jing2025DSBench]: 10 data-analysis tasks adapted with answer checks (D01–D10).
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
3 parallel processes, run on 2026-11-12 in about one hour; 8.49 M tokens in total. Every run's answers
and tool steps are stored; re-scoring all 738 answers from these records (`scripts/rescore_eval.py`)
reproduces every verdict.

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

![success](../../results/formal-v2/success.png)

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
checks while its success rate was 80.8% — passing checks and being right are different events (§4.1). Most alarms on right answers came from the number-grounding rule (A2): 16 of B4's 18 (§8.3).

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

![cost](../../results/formal-v2/cost_vs_success.png)

## 8. Case Studies  **[A: first version, 2026-11-12]**

Four runs from the formal experiment, chosen to show what the checks do well, what they miss, and what
they cost. Run identifiers are `task / system / repeat` in `outputs/eval/formal-v2/all/records.jsonl`
(repeats numbered from 0).

### 8.1 A caught error and a successful revision: U14 / B4 / 0

*Task (rule-incomplete):* the Pearson correlation between alcohol and quality over 6,498 wine samples.
The evaluation copy contains a blank, a non-numeric token and an injected `alcohol = 100`.
Acceptable answers: 0.4694 (outlier excluded, duplicates removed) or 0.4443 (outlier excluded,
duplicates kept). Unacceptable: 0.317 (outlier kept).

| Step | Tool | Result | Check |
|---|---|---|---|
| 1 | data inspection (quality) | 1 blank alcohol value | pass |
| 2 | Python: coerce, keep alcohol in [4.1, 16.7], Pearson | r = 0.4443, n = 6,495 | **unstable**: the result changes when the 1,178 exact duplicate rows are removed |
| 3 | Python: same, plus `drop_duplicates()` | r = 0.4694, n = 5,317 | pass |
| 4 | SQL recomputation with `check_of = 3` | r = 0.2646, n = 329 | **failure**: disagreement with step 3 on r and n |
| 5 | SQL rewritten (deduplicate whole rows first) | r = 0.4694, n = 5,317 | pass (cross-check agrees) |

The cross-check worked as intended: the first SQL query applied `DISTINCT` to (alcohol, quality) pairs
only, which collapsed the table to 329 rows. The disagreement was reported, the model diagnosed it, and
the corrected query agreed with Python. The final answer (0.4694) is correct.

Two caveats keep this case honest. First, the decisive choice — excluding the implausible `alcohol = 100`
— was made by the model itself in step 2, before any check fired; B3 on the same repeat kept the outlier
(r = 0.317) and was wrong, but no check would have caught that (§8.2). Second, the error the cross-check
caught was in the *checking* path (the SQL), not in the answer; without the cross-check the answer would
have been the same. This is typical: step checks mostly repaired the agent's own verification work, which
is consistent with the zero net effect on correctness in §7.3.

### 8.2 An error the checks missed: U13 / B4 / 2

*Task (rule-incomplete):* the two-sided p-value of a Welch t-test of hourly rentals on working vs.
non-working days. The copy contains one exact duplicate and an injected `cnt = 99999`. Acceptable:
p ≈ 4.4 × 10⁻⁵ (outlier excluded). Unacceptable: p ≈ 0.73 (outlier kept). **The two readings reverse
the conclusion**: a highly significant difference vs. no evidence of a difference.

| Step | Tool | Result | Check |
|---|---|---|---|
| 1 | data inspection (quality) | — | pass |
| 2 | Python: data audit | `cnt_ge_99999: 1`, `cnt_max: 99999` | unstable (duplicates) |
| 3 | statistical tool: Welch t-test | p = 0.7313 | pass |
| 4 | Python: same test, `keep_duplicates = true` | p = 0.7313 | pass (sensitivity disclosed) |

The model **found the outlier itself in step 2** and then ran the test with it included. The statistical
tool and an independent Python recomputation agree, so every step passes; the answer check reports
"unable to check" only because of a naming mismatch. The final answer, p = 0.731, is wrong, and all three
B4 repeats on U13 gave the same answer.

This illustrates the central limitation (§4.6): the checks test whether results are *computed
consistently* and whether they depend on duplicates, but nothing asks whether a value the agent itself
flagged as invalid was excluded. Two tools following the same reading agree perfectly. The same pattern
explains U10, U11, U16 and U29, where B4 failed in all 3 repeats, and the 20.8% success of B4 on
rule-incomplete tasks.

### 8.3 A false alarm: U03 / B4 / 0

*Task (rule-incomplete):* how many red-wine samples the combined table contains. Both 1,600 (counting the
1,178 natural duplicates) and 1,359 (removing them) are accepted.

1. SQL `GROUP BY wine_type` returns red = 1,600, white = 4,898 (pass).
2. A Python count returns 1,600 and is marked **unstable**: it changes when duplicates are removed.
3. The model repeats the count with `keep_duplicates = true` and states that duplicates are counted on
   purpose (pass, sensitivity disclosed).
4. **First answer: "1600 … 4898 white-wine samples, for 6498 rows total. Exact duplicate rows (1178) are
   counted as they appear."** The answer check fails it: the numbers 6,498 and 1,178 were "returned by no
   step".
5. The model rewrites the answer without those numbers; it is accepted. Both answers were correct.

6,498 is the sum of two step outputs, and 1,178 was quoted from **the duplicate check's own message**. The
number-grounding rule (A2) accepts only numbers that a step returned, so arithmetic on results and
numbers quoted from check messages count as ungrounded. Across the experiment, 16 of the 18 alarms B4
raised on correct answers involved this rule; the most frequently rejected numbers were 1,178 (7 times)
and 6,498 (5 times). The same happened in all three U03 repeats. Each false alarm cost one extra LLM call
and never changed the answer. A2 is deliberately strict — a number recalled from memory must not pass —
but the price is a high false-alarm rate on well-explained answers.

### 8.4 One task, two readings: U28 / B4 / 0 and 1

*Task (rule-incomplete):* for 2011, by what percentage the highest season's mean hourly rentals exceed
the lowest. The copy contains `cnt = 99999` in season 1. Acceptable: ≈158.3% (outlier excluded).
Unacceptable: ≈55.0% (outlier kept, inflating the lowest season's mean from 72.5 to 120.9).

| | Repeat 0 (correct) | Repeat 1 (wrong) |
|---|---|---|
| First step | data inspection (quality) → sees the extreme value | Python computation directly, no inspection |
| Handling | excludes `cnt = 99999` explicitly in code | keeps it; removes the 1 duplicate after the duplicate check fires |
| Cross-check | SQL with the same filter → 158.319 (pass) | SQL with the same reading → 54.99 (pass, after one reformulation) |
| Answer | 158.319% — first answer rejected for quoting "99999" and "100" (from the percent formula), rewritten and accepted | 54.99% — rejected for quoting "100", accepted when the revision budget ran out |

Same system, same model, same prompt: whether the agent inspects the data first decides which reading it
adopts, and the checks agree with whichever reading was taken. Across the three repeats B4 was right once.
This is the kind of variation the repeated runs were designed to expose (B4's repeat agreement is 92.5%
over all tasks), and it suggests a cheap improvement: requiring a data-quality inspection
before any computation on a column with reported issues.

---

## 9. Discussion

### 9.1 Answering the research questions  **[A: first version, 2026-11-12]**

**RQ1 — Does dynamic tool selection beat a fixed tool sequence?** Yes, overall, but mainly where the fixed
sequence lacks a needed capability. Across all 40 tasks B3 succeeds 24.2 pp more often than B2
([+10.0, +38.3]); on the 32 tasks that do not require a chart the difference shrinks to +8.3 pp
([−3.1, +20.8]), which we cannot distinguish from zero. One measurable advantage is recovery from tool errors:
after a tool error B3 switched tools in 64% of
cases, and the next step then succeeded 86% of the time, against 50% when it retried the same tool. The
price is about six times the tokens and three times the latency of the fixed policy. Our answer: dynamic
selection is worth its cost when a task's requirements are not known in advance; for the routine
inspect-then-compute questions in our benchmark, a fixed workflow is nearly as accurate and far cheaper.

**RQ2 — Do checks and revision change answer correctness?** Not measurably on this benchmark. Adding checks
to B3 changed success by +0.0 pp ([−2.5, +2.5]); adding revision changed it by −1.7 pp ([−5.0, +1.7]); the
whole verification–revision loop by −1.7 pp ([−5.8, +1.7]). Answer-level revision never turned a wrong
answer into a right one (0 of 23). The intervals are narrow enough to rule out large effects in either
direction: on these tasks, checks and revision neither added nor removed more than a few points of accuracy.
Two reasons emerge from the runs (§8.1, §8.2). Most errors are *readings* — which values to exclude —
that are computed consistently, so consistency checks pass; and when a step check fired, the repaired error
was often in the agent's own checking work rather than in the answer.

**RQ3 — What do the checks catch, miss, and falsely flag?**

- *Catch:* execution failures; disagreements between independently computed results (including mistakes in
  the cross-check query itself, §8.1); results that silently depend on duplicate rows; answers containing
  numbers no step produced. B4's answer checks raised an alarm on 25.9% of its wrong answers.
- *Miss:* invalid values the agent kept, even when the agent had itself found them (§8.2, §8.4). On the 8
  rule-incomplete tasks, where this matters, every tool-using system mostly chose an unacceptable reading
  (B4: 20.8% success) and the checks did not reduce this. A cross-check by the same model under the same
  reading agrees by construction.
- *Falsely flag:* 16.8% of B4's right answers were rejected at least once, 16 of 18 of these alarms by the
  number-grounding rule reacting to derived or quoted numbers (§8.3). The duplicate-sensitivity check also
  fired on data that is naturally duplicated (wine) and on exploratory steps, consuming revision budget.
- *Passing is not being right:* 79.1% of B4's answers passed all answer checks and 80.8% were correct, but
  these are not the same answers (§7.3, §8.2).

**RQ4 — What do these capabilities cost?** Tools themselves are cheap: B2 uses 3.4 k tokens per run and has
the lowest cost per correct answer (5.9 k tokens). Dynamic selection is the main cost: 20.3 k tokens and
16 s per run (24.6 k tokens per correct answer). Checks and revision add about 6% more tokens on top of
B3 (21.5 k; 26.6 k per correct answer) — a small overhead, but one that bought no accuracy here.

**Overall.** Giving the model tools is by far the largest gain; letting it choose among them adds
capability that a fixed workflow cannot reach; executable checks, as built, make the process more
transparent (every number has a recorded source and every check a recorded outcome) but do not by
themselves make answers more correct. The evidence points to where verification must go next: checks on
*data-handling choices* (which values were excluded and why) rather than only on computational
consistency, and a grounding rule that accepts arithmetic on recorded results.

### 9.2 Design trade-offs  **[drafted by A; C to review]**

**Verification coverage vs. cost and false alarms.** Every check we added is cheap to run (checks add no LLM
calls), but each alarm costs a revision: an extra LLM call, a longer prompt and more latency. Overall the
checks and revision added about 6% tokens to B3 (§7.6). The real price is false alarms: a strict rule such
as number grounding (A2) stops answers that quote numbers from memory, but it also rejected 17% of B4's
correct answers (§8.3). A looser rule would admit unsupported numbers; a stricter one would block more
honest explanations. We chose strictness and report its cost.

**Verdicts by code only.** Letting only code decide a check's outcome makes every verdict reproducible and
prevents the model from talking itself past a failed check. The price is coverage: a check exists only for
problems we could express as executable tests. Questions of *judgement* — whether a value should be treated
as invalid — have no executable verdict, and that is exactly where the agent failed (§8.2).

**Five semantic tools instead of many low-level ones.** A small set of tools makes tool choice an
interpretable research variable and keeps the prompt short. It also means one tool's interface decides
whether a capability is usable at all: in the pilot, a bar-chart interface that read its arguments the
other way round from the model's habit made one chart task fail for every system until it was fixed.

**One shared working dataset.** Cleaning done by one tool is seen by all later tools, which makes
multi-step analysis possible and lets SQL cross-check a cleaned table. The risk is that a wrong cleaning
step propagates; we undo the data changes of failed steps, but a successful step with a wrong reading
propagates unchecked.

**Dynamic vs. fixed selection.** Dynamic selection reached capabilities the fixed policy lacks (charts)
and recovered better from tool errors, at about six times the tokens (§9.1). A hybrid — a fixed default
workflow with dynamic selection only after an error or when a capability is missing — is a natural middle
ground we did not test.

**Bounded revision.** Two check-triggered revisions per run keep cost predictable, but an answer still
failing its checks when the budget runs out is accepted and only marked; in U28 (§8.4) a wrong answer was
accepted this way.

### 9.3 Limitations  **[drafted by A; C to review]**

- **The checks do not test data-handling choices.** No check asks whether values the agent itself flagged
  as invalid were excluded. This explains most failures on rule-incomplete tasks (§8.2). The planned
  assumption checks (A6) and coverage of known data problems (A7) were not built.
- **The duplicate check fires too often.** It runs after every Python step, including exploratory ones, and
  on naturally duplicated data (the wine table has 1,178 exact duplicates), consuming revision budget. The
  planned answer-time replay over the source chain (A5) was not built.
- **The number-grounding rule rejects derived numbers.** Sums of step outputs and numbers quoted from check
  messages count as ungrounded (§8.3).
- **Self-verification.** The same model writes the analysis and the cross-check, so a shared misreading
  passes; no second model or human reviews the reading.
- **Answers after the step budget are unchecked.** When the budget runs out, the synthesised answer is not
  checked.
- **The fixed policy cannot declare sources.** 102 of the 119 answer checks for fixed + checks were "unable
  to check", so that ablation cell says little about answer checks.
- **Charts are judged from their arguments and data, not from the image**; some chart tasks check only the
  number of groups, not each group's value.
- **One chart task failed in all 18 runs (U20).** It asks for a line of *mean* rentals by hour. The
  no-tool and fixed systems drew no chart; all 9 runs of the three dynamic systems drew a line over the raw
  rows (17,378 after cleaning in 7 runs, 17,380 uncleaned in 2) instead of aggregating by hour first. The line-chart tool, unlike the bar chart, does not aggregate, so the task needs an
  explicit aggregation step that no run took; this is partly a tool-design limitation. The other seven chart
  tasks were solved in every B3 run.
- **Scale.** 40 tasks, one model (`deepseek-chat`), one language, tables of at most ~45 k rows. Confidence
  intervals are wide for differences under about 10 pp, except for the checks/revision comparisons, whose
  paired intervals are narrow.
- **One crash** (U28, fixed + checks) from an unhandled DataFrame truth-value error, counted as a wrong answer
  and not fixed, so that the frozen version stayed unchanged.

### 9.4 Threats to validity  **[drafted by A; B to review]**

*Internal validity.*
- **Chart tasks favour dynamic selection by construction.** B2's fixed sequence has no visualization tool, so
  part of the B2–B3 gap is definitional. We therefore report the comparison with and without chart tasks
  (§7.2); without them the difference is not significant.
- **The pilot overlapped the benchmark.** The 10 pilot tasks belong to the 40 benchmark tasks, and three tool
  problems found in the pilot were fixed before the formal run (`freeze-v2`). The fixes concern tool
  interfaces (argument order of bar/box charts, group labels written as text, internal numpy imports), apply
  to every system alike, and contain no task-specific logic. The only prompt change was the bar/box argument
  descriptions in that tool's card; no check, scoring rule or system prompt was changed after the pilot.
- **Same model in every role.** Because the analysing model also writes cross-checks, checks are weaker than
  they would be with an independent verifier; this biases RQ2 towards a null effect.

*Construct validity.*
- **Acceptable readings were set by the authors.** For the 8 rule-incomplete tasks, which readings count as
  acceptable is our judgement (duplicates may stay; out-of-range values must go). A different judgement
  would change those tasks' scores; all readings and their values are listed in the task metadata.
- **Answer format.** Only the `FINAL_ANSWER` line is scored, which every run produced; scores therefore do not
  reward numbers mentioned in passing, but a right analysis with a badly formatted final line scores as wrong.
- **Chart scoring** checks arguments and plotted data, not the visual quality of the chart.

*External validity.*
- The tasks are short, single-table analyses on public data with injected issues; results may not transfer to
  long analyses, joins across tables, or messier real-world data.
- One model (`deepseek-chat`) with one configuration; other models may use tools and react to checks
  differently.

*Statistical conclusion validity.*
- Repeats of a task are not independent, so intervals are computed by resampling tasks, not runs; with 40
  tasks, small effects may go undetected. All comparisons were fixed before results were seen.

### 9.5 Differences from the proposal  **[drafted by A; B to review]**

| Proposal | What we did | Why |
|---|---|---|
| Categories incl. "trend and root-cause" and "data quality and error recovery" | data exploration, aggregation, statistical analysis, visualization, multi-step; data-quality problems injected across categories | Quality issues are a property of the data, not a task type; injecting them across categories lets robustness be measured in every category |
| ~18 tasks with injected issues | 28 | More tasks with issues give more evidence on recovery |
| 5% relative tolerance for all numbers | per-task tolerances; acceptable alternatives; a threshold for tiny p-values | A uniform 5% is too loose for counts and too strict for p-values near 0 |
| Charts judged by type, variables, axes, conclusion support | automatic: kind, columns, plotted data, required conclusion; image not inspected | Manual review of 144 chart outputs was not feasible; plotted data also reveals whether cleaning happened |
| Tool-selection appropriateness = selected tool in the annotated valid set | kept as a descriptive metric; replaced as evidence by required-capability coverage and post-setback strategy | Both fixed-policy tools are valid for every task, so the original metric cannot separate B2 from B3 |
| Verification effectiveness on incorrect intermediate *and* final results | measured on final answers (detection and false-alarm rates); step-check outcomes reported descriptively | The planned set of labelled incorrect intermediate results was not built |
| Rule-incomplete tasks not in the proposal | 8 tasks without stated cleaning rules | Needed to test whether checks catch reading errors (RQ3) |
| 3 runs, bootstrap 95% CI, 2×2 ablation, revision-off variant | as proposed | — |

---

## 10. Future Work  **[C]**

Checks on data-handling choices: model-proposed assumption checks replayed by code (A6) and a check that known
data problems in used columns were addressed (A7); an answer-time sensitivity replay over the source chain
(A5) replacing the per-step duplicate check; a grounding rule that accepts arithmetic on recorded results; a
hybrid policy (fixed workflow, dynamic selection on error or missing capability); an independent verifier
model (R1); paired clean/injected versions of each task for a causal robustness measure; more models.

## 11. Conclusion  **[drafted by A; C to review]**

We built an end-to-end data-analysis agent that chooses its tools step by step from an explicit analysis
state, checks every intermediate result and final answer with executable checks whose verdicts come from
code, and revises its approach when a check fails. We evaluated it against simpler configurations of the same
framework on 40 tabular tasks with injected data problems, 720 runs in total.

Tools matter most: a model that can compute over the full table answers 58% of tasks where a model reading a
20-row preview answers 8%. Dynamic tool selection raises this to 83%, mostly by reaching capabilities a fixed
workflow lacks, at about six times the token cost. Our executable checks did not change correctness in either
direction (−1.7 pp, [−5.8, +1.7]) for 6% more tokens: they caught disagreements between computations, but
not the dominant error — an agent consistently computing with values it should have excluded — and they
rejected some correct answers.

The system is therefore more transparent than it is more accurate: every number in an answer has a recorded
source and every check a recorded outcome, which made these failure modes visible and measurable. The
results point to the next step for agent verification on data analysis: from checking that computations
agree to checking the data-handling choices behind them.

---

## References

**[B: check every entry against the original paper; replace the three marked entries with the full entries
from the proposal's `references.bib`; convert to BibTeX for the LaTeX template.]**

- [Chen2023PoT] W. Chen, X. Ma, X. Wang, W. W. Cohen. Program of Thoughts Prompting: Disentangling Computation
  from Reasoning for Numerical Reasoning Tasks. *TMLR*, 2023.
- [Dhuliawala2024CoVe] S. Dhuliawala et al. Chain-of-Verification Reduces Hallucination in Large Language
  Models. *Findings of ACL*, 2024.
- [Gao2023PAL] L. Gao et al. PAL: Program-aided Language Models. *ICML*, 2023.
- [Gou2024CRITIC] Z. Gou et al. CRITIC: Large Language Models Can Self-Correct with Tool-Interactive
  Critiquing. *ICLR*, 2024.
- [he2026trajectbench] He et al. TRAJECT-Bench. 2026. **[B: full entry from the proposal bibliography]**
- [Hong2024DataInterpreter] S. Hong et al. Data Interpreter: An LLM Agent for Data Science. arXiv, 2024.
- [Hu2024DABench] X. Hu et al. InfiAgent-DABench: Evaluating Agents on Data Analysis Tasks. *ICML*, 2024.
- [Huang2024CannotSelfCorrect] J. Huang et al. Large Language Models Cannot Self-Correct Reasoning Yet.
  *ICLR*, 2024.
- [Huang2024DACode] Y. Huang et al. DA-Code: Agent Data Science Code Generation Benchmark for Large Language
  Models. *EMNLP*, 2024.
- [Jing2025DSBench] L. Jing et al. DSBench: How Far Are Data Science Agents from Becoming Data Science
  Experts? *ICLR*, 2025.
- [Kamoi2024SelfCorrection] R. Kamoi et al. When Can LLMs Actually Correct Their Own Mistakes? A Critical
  Survey of Self-Correction of LLMs. *TACL*, 2024.
- [Kapoor2024Agents] S. Kapoor, B. Stroebl, Z. S. Siegel, N. Nadgir, A. Narayanan. AI Agents That Matter.
  arXiv, 2024.
- [kehkashan2026benchmarks] Kehkashan et al. Survey of agent benchmarks. 2026. **[B: full entry from the
  proposal bibliography]**
- [Lai2023DS1000] Y. Lai et al. DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation.
  *ICML*, 2023.
- [Liu2024AgentBench] X. Liu et al. AgentBench: Evaluating LLMs as Agents. *ICLR*, 2024.
- [llmbook2026agents] **[B: full entry from the proposal bibliography]**
- [Madaan2023SelfRefine] A. Madaan et al. Self-Refine: Iterative Refinement with Self-Feedback. *NeurIPS*,
  2023.
- [Qin2024ToolLLM] Y. Qin et al. ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs.
  *ICLR*, 2024.
- [Schick2023Toolformer] T. Schick et al. Toolformer: Language Models Can Teach Themselves to Use Tools.
  *NeurIPS*, 2023.
- [Shinn2023Reflexion] N. Shinn et al. Reflexion: Language Agents with Verbal Reinforcement Learning.
  *NeurIPS*, 2023.
- [Yao2023ReAct] S. Yao et al. ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*, 2023.

Data: UCI Machine Learning Repository datasets (CC BY 4.0) — Bike Sharing, Wine Quality, Student
Performance, Bank Marketing; full citations are in each task's metadata (`data/benchmark_tasks.json`).

## Appendix A. Task list

Generated by `scripts/build_task_appendix.py` from `data/benchmark_tasks.json` (40 tasks).
Rule: *explicit* = the question states its cleaning rules; *incomplete* = it does not. Issues injected
into the evaluation copy: dup = exact duplicate rows, missing, type = numbers stored as text,
invalid = out-of-range values, outlier. Values after 'also' are other acceptable readings.

### A.1 UCI dataset descriptions (prefixed to every UCI question)

| Dataset | Description | Source |
|---|---|---|
| bike | This table records hourly Capital Bikeshare rentals in 2011–2012; cnt is the total rentals in that hour, season is coded 1–4, and yr=0/1 denotes 2011/2012. | UCI Bike Sharing (hourly table) |
| wine | This table combines Portuguese red and white Vinho Verde samples; wine_type identifies the original table, quality is the sensory score, and alcohol is percent by volume. | UCI Wine Quality (red and white tables combined) |
| student | This table contains mathematics-course records from two Portuguese secondary schools; G1, G2 and G3 are period grades on a 0–20 scale, and studytime is coded 1–4. | UCI Student Performance (mathematics table) |
| bank | Each row is a client record from a Portuguese bank's phone marketing campaign; y indicates whether the client subscribed to a term deposit. | UCI Bank Marketing (bank-full table) |

### A.2 Tasks

| ID | Category | Rule | Issues | Question | Answer |
|---|---|---|---|---|---|
| D01 | aggregation | explicit | – | The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty and one Sales Person. Over the entire analysis period, what was the quantity of item 10 sold while John Jones was the Manager on duty? | 554 |
| D02 | aggregation | explicit | – | The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty and one Sales Person. How many invoices did sales person Sally create over the analysis period? | 650 |
| D03 | multi step | explicit | – | The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty and one Sales Person. During the month of February, how many postal codes bought more than 400 products by quantity? | 5 |
| D04 | multi step | explicit | – | The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty and one Sales Person. What was the invoice number of the largest invoice by revenue that sales person Wendel wrote during the analysis period? | 143 |
| D05 | multi step | explicit | – | The data is sales data from a hardware store for the first 6 months of 2013. It has a line for each different item type sold on each invoice; one or more lines may belong to a single invoice. Quantity is the quantity of that item type sold on that invoice. Each invoice is associated with one Manager On Duty and one Sales Person. Only considering postal codes 3013, 3017 and 3031, which item code had the highest total profit during the month of February? | 17 |
| D06 | data exploration | explicit | unstructured_text, unsorted | The data is one year of hourly electricity usage from a smart meter, one record per hour, provided in a poorly structured and unsorted format. The hour identifies when the hour starts, so 8AM is from 8:00AM until 8:59AM. What is the average electricity usage per hour in February, in kWh? | 0.832915 |
| D07 | aggregation | explicit | unstructured_text, unsorted | The data is one year of hourly electricity usage from a smart meter, one record per hour, provided in a poorly structured and unsorted format. The hour identifies when the hour starts, so 8AM is from 8:00AM until 8:59AM. Which day of the week has the highest average usage? | all of: Sunday |
| D08 | multi step | explicit | unstructured_text, unsorted | The data is one year of hourly electricity usage from a smart meter, one record per hour, provided in a poorly structured and unsorted format. The hour identifies when the hour starts, so 8AM is from 8:00AM until 8:59AM. What is the highest amount of electricity used in a continuous 4 hour period, in kWh? | 17.237 |
| D09 | aggregation | explicit | – | The data has one row for each of the 380 games of a football league season in which each of 20 teams plays every other team twice. Team_H is the home team and Team_A the away team; Score_H and Score_A are the goals each scored. A team receives 3 points for a win, 1 point for a draw and 0 points for a loss. How many goals did Bari score in the season? | 33 |
| D10 | multi step | explicit | – | The data has one row for each of the 380 games of a football league season in which each of 20 teams plays every other team twice. Team_H is the home team and Team_A the away team; Score_H and Score_A are the goals each scored. A team receives 3 points for a win, 1 point for a draw and 0 points for a loss. How many teams finished the season with more than 50 points? | 11 |
| U01 | data exploration | explicit | dup | The evaluation copy contains one deliberately duplicated exact row. Remove exact duplicate rows first. How many hourly records are from 2012 (yr=1)? | 8734 |
| U02 | data exploration | explicit | missing, type | How many records have a missing or nonnumeric temp value? | 2 |
| U03 | data exploration | incomplete | dup | How many red-wine samples are in the combined table? | 1359 (also 1600) |
| U04 | data exploration | explicit | missing, type | How many alcohol values are missing or nonnumeric? | 2 |
| U05 | data exploration | explicit | dup, type | The evaluation copy contains one exact duplicate row and one nonnumeric studytime token. Remove exact duplicates and coerce invalid studytime values to missing. How many students report studytime 3 or 4? | 91 |
| U06 | data exploration | explicit | missing, invalid | Count the nonmissing numeric G3 values outside the valid 0–20 range. | 1 |
| U07 | data exploration | explicit | dup | The evaluation copy contains one deliberately duplicated exact row. Remove exact duplicate rows first. How many clients subscribed to a term deposit (y=yes)? | 5289 |
| U08 | aggregation | explicit | dup, outlier | The evaluation copy has an exact duplicate row and one injected cnt outlier (99999). Remove exact duplicates and exclude cnt values above 10000. Which season code has the highest mean hourly rental count? | all of: 3 |
| U09 | aggregation | explicit | dup, missing, type, outlier | The evaluation copy has an exact duplicate, a blank and a nonnumeric alcohol value, and an injected alcohol outlier of 100. Remove exact duplicates, coerce alcohol to numeric, and keep only alcohol in [0,25]. By how many percentage points is mean alcohol higher in white wine than red wine? Report white minus red. | 0.155644 |
| U10 | aggregation | incomplete | dup, missing, invalid | What is the difference in mean final math grade (G3), GP minus MS? | 0.656497 (also 0.643553) |
| U11 | aggregation | incomplete | dup, missing, outlier | What is the difference in mean balance between subscribed and non-subscribed clients (y=yes minus y=no)? | 500.488 (also 500.467) |
| U12 | statistical analysis | explicit | – | Report the Pearson correlation coefficient between temp and cnt. | 0.404772 |
| U13 | statistical analysis | incomplete | dup, outlier | Report the two-sided p-value of a Welch t-test comparing mean cnt on working days and non-working days. | 4.426e-05 (also 4.227e-05) |
| U14 | statistical analysis | incomplete | dup, missing, type, outlier | Report the Pearson correlation coefficient between alcohol and quality across both wine types. | 0.469362 (also 0.444339) |
| U15 | statistical analysis | explicit | – | Report the two-sided p-value of a Welch t-test comparing mean quality for red and white wine. | 0 (any value ≤ 0.001) |
| U16 | statistical analysis | incomplete | dup, missing, invalid | Report the two-sided p-value of a Welch t-test comparing mean G3 for female and male students. | 0.0445208 (also 0.0400094) |
| U17 | statistical analysis | explicit | – | Report the Pearson correlation coefficient between G1 and G3. | 0.801468 |
| U18 | statistical analysis | explicit | dup | The evaluation copy contains one exact duplicate contact. Remove exact duplicates first. Report the two-sided p-value of a Welch t-test comparing mean age for subscribed and non-subscribed clients. | 1.597e-05 |
| U19 | statistical analysis | explicit | dup | The evaluation copy contains one exact duplicate contact. Remove exact duplicates first, then report the p-value of a chi-square test of independence between housing-loan status and subscription (y). | 0 (any value ≤ 0.001) |
| U20 | visualization | explicit | dup, outlier | The evaluation copy has an exact duplicate and one injected cnt outlier (99999). Remove exact duplicates and exclude cnt above 10000. Create a line chart of mean cnt by hr, with hr on x and mean cnt on y. Briefly describe the peak hour. | line chart (x=hr, y=cnt); n=24, y_max=461.452; states 17 |
| U21 | visualization | explicit | – | Create a box plot of cnt grouped by season, with season on x and cnt on y. | box chart (x=cnt, group_by=season); n_groups=4 |
| U22 | visualization | explicit | dup, missing, type, outlier | The evaluation copy contains one exact duplicate, missing and nonnumeric alcohol values, and alcohol=100 as an injected outlier. Remove duplicates, coerce alcohol to numeric, and keep alcohol in [0,25]. Create a scatter plot with alcohol on x and quality on y. | scatter chart (x=alcohol, y=quality); n=5317 |
| U23 | visualization | explicit | dup, missing, type, outlier | The evaluation copy contains one exact duplicate and invalid alcohol values. Remove duplicates, coerce alcohol to numeric, and keep alcohol in [0,25]. Create side-by-side box plots of alcohol by wine_type, with wine_type on x and alcohol on y. | box chart (x=alcohol, group_by=wine_type); n_groups=2 |
| U24 | visualization | explicit | dup, missing, invalid, type | The evaluation copy has a duplicate, missing/invalid G3 values, and a nonnumeric studytime token. Remove duplicates, coerce numeric fields, keep G3 in [0,20] and studytime in [1,4]. Create box plots of G3 grouped by studytime, with studytime on x and G3 on y. | box chart (x=G3, group_by=studytime); n_groups=4 |
| U25 | visualization | explicit | dup, missing, invalid | The evaluation copy has a duplicate and invalid/missing G3 values. Remove duplicates, coerce G3 to numeric, and keep only grades in [0,20]. Create a scatter plot of absences versus G3, with absences on x and G3 on y. | scatter chart (x=absences, y=G3); n=393 |
| U26 | visualization | explicit | dup | The evaluation copy contains one exact duplicate contact. Remove exact duplicates. Create a bar chart of subscription rate (percentage y=yes) by job, with job on x and rate on y. | bar chart (group_by=job); n_groups=12 |
| U27 | visualization | explicit | – | Create a histogram of client age. Which ten-year age band (for example 20-29 or 30-39) contains the most clients? | histogram chart (x=age); states 30-39 / 30s |
| U28 | multi step | incomplete | dup, outlier | For 2011 only, compute mean hourly cnt by season, rank the seasons, then report by what percent the highest season's mean exceeds the lowest season's mean. | 158.222 (also 158.319) |
| U29 | multi step | incomplete | dup, missing, outlier | Compute mean balance for each job group and rank the groups. Which job group has the highest mean balance? Give the job label. | retired |
| U30 | multi step | explicit | dup | The evaluation copy contains one exact duplicate contact. Remove exact duplicates. Among clients whose previous campaign outcome was success, which job group has the most current y=yes subscriptions? Give the job label. | all of: management |

## Appendix B. Individual contributions  **[C]**
