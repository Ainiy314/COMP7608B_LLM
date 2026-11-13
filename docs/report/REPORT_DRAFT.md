# Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification

COMP7608B Final Report — **DRAFT v4, 2026-11-13 (rounds 4 and 5, with formal results).** Chapters 1, 3, 4 and 6 describe
the final system (round 5, `configs/experiment_v5.json`, tag `freeze-v5`; round 4 differs only by a display defect, §7.10). Chapter 7 has the round-4 formal results
(`results/formal-v4/`). Chapter 8
keeps the round-2 formal experiment (formal-v2) and explains why verification was redesigned. Sections marked
**[TODO]** wait for results or for the course template. Chapter owners follow `docs/team/WEEK_PLAN.md` §5
(A: 7, 8, 9.1; B: 2, 5, 6, 9.4, 9.5, App. A; C: 1, 3, 4, 9.2, 9.3, 10, 11, App. B).

---

## 1. Introduction

### 1.1 Motivation

Analysts increasingly ask large language models (LLMs) questions about tabular data in natural language.
Answering such a question is rarely one computation: the data has to be inspected, cleaned (duplicates,
missing values, wrongly typed entries, outliers), aggregated or tested, and sometimes plotted. Two failure
modes are common. A model answering from a single prompt cannot compute over the full table and tends to
produce plausible but unsupported numbers. A tool-using agent that follows a fixed workflow cannot adapt
when the data or an intermediate result is unexpected. And in both cases the answer may silently depend on
a data-handling choice — keep or drop an impossible value — that nobody examined. DSBench reports that the
best data-science agent solves only 34.12% of realistic tasks [Jing2025DSBench].

We build an end-to-end agent that (i) chooses its next tool from the current analysis state, (ii) can
choose to *verify* an earlier result — recompute it under another data treatment, check a column against a
valid range, or recompute it with another tool — and (iii) before releasing an answer, is shown the
data-quality problems its computation touched but never examined, together with the result under the
alternative treatment, and decides again. Every answer carries a reliability flag. We measure what each
capability contributes and at what cost.

### 1.2 Research questions

| | Question | Compared systems |
|---|---|---|
| RQ1 | Does dynamic tool selection beat a fixed tool sequence? | B2 vs. B3 |
| RQ2 | Does agent-chosen verification with a pre-answer review let the agent find and correct its own errors? | B3 vs. B4; B4 without the review; first vs. final answer |
| RQ3 | What does verification catch and miss, and how well does the reliability flag mark wrong answers? | detection and false-alarm rates; case studies |
| RQ4 | What do these capabilities cost? | tokens, LLM calls, steps, latency, tokens per correct answer |

### 1.3 Contributions

1. A working agent with six tools — including a `verification` tool the agent chooses like any other —,
   an explicit analysis state, and a web interface that shows every decision, tool result, check and review.
2. A verification design in which code computes evidence and the agent decides: sensitivity replays of a
   step under alternative data treatments, range checks, tool-to-tool recomputation; automatic guardrails
   only for execution failures; a one-time pre-answer review; a reliability flag on every answer.
3. A 40-task benchmark (10 adapted from DSBench, 30 built on four UCI datasets) with injected data-quality
   problems, rule-incomplete tasks that admit several readings, and code-computed ground truth.
4. An evaluation that reports, besides accuracy and cost, how the agent's answer evolved during a run, and
   an account of two earlier verification designs that did not work and why (chapter 8).

---

## 2. Related Work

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
agents across several interactive environments. These works motivate treating tool choice as a model
decision. Our RQ1 examines its value through a controlled comparison with a fixed workflow on the same
tasks; we do not claim that prior work has never evaluated fixed workflows.

Final-answer accuracy alone hides whether tools were selected, parameterised and ordered correctly
[he2026trajectbench]. Agent evaluation should extend beyond task completion to cost efficiency and safety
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
external feedback is available. Our design takes this position seriously: the feedback the agent reflects
on is external and executable — a replay of a step under another data treatment, a range check, a
recomputation with another tool — never the model's opinion of its own answer; the agent chooses which
evidence to gather and decides what to do with it.

Our results add evidence from the data-analysis setting. In our first design, executable checks that tested
whether computations agree did not change answer correctness (§8.1.3): the dominant error was a *consistent*
computation under a wrong reading of the data, where two independent tools agree and no external signal
exists. The current design therefore supplies feedback on the data-handling choices themselves (§4.2, §4.4).
With that feedback the agent still rarely revised its answer (§7.3, §7.8, §7.10): providing this external
evidence was not sufficient for reliable correction in our setting.

---

## 3. System Design

### 3.1 Overview  **[TODO: C — replace with the architecture figure]**

```
Vue web UI  --HTTP-->  FastAPI backend  -->  build_system(config)  -->  Agent | NoToolsBaseline
Agent.run:  task understanding
            loop (<= 8 steps) {
              select one action from the state (LLM)  ->  execute the tool  ->  update the state
              -> guardrails (execution errors, invalid statistics) -> revision on failure
            }
            final answer -> pre-answer review (once) -> answer + reliability flag
Tools:      data_inspection | python_analysis | sql_analysis | statistical_analysis | visualization
            | verification (only in systems with verification)
```

A *system* is a configuration (`configs/experiment_v5.json`), not separate code: the web UI, the API and the
experiment runner construct every system through the same function, and **every dynamic system uses the same
system prompt**. Systems differ only in their tool list and control-flow switches, so a difference between
two systems is caused by a mechanism, not by prompt wording.

### 3.2 Task understanding and analysis state

At the start of a run the agent extracts the objective, the expected output and candidate operations from
the question. It then maintains an explicit `AnalysisState`: the task, the original and the current working
dataset (with every step that changed it, and the data each step ran on), completed actions with their
arguments and results, data-quality findings, failed attempts, held or rejected answers, and open
questions. Each decision is made from a rendering of this state, so a result, an error or a verification
in step *k* is visible when step *k+1* is chosen. Every result shown to the model is a compact text view
(capped at 800 characters), never a raw table or image.

### 3.3 Dynamic tool selection

At each step the LLM receives tool cards (description, capabilities, input schema, cost and reliability
priors) and the state, and returns JSON: an interpretation of the latest result, a relevance / reliability /
cost assessment of each candidate tool, the selected tool and its arguments, or a final answer with its
source steps. **The model chooses; code only validates**: the tool must exist, required arguments must be
present, and an identical call that already failed is rejected. No code ranks or picks tools. Runs are
bounded by 8 steps.

### 3.4 Tools

| Tool | Purpose | Notes |
|---|---|---|
| `data_inspection` | overview, schema, missing values, duplicates, describe, quality report (missing, whole-row duplicates, numbers stored as text, 3×IQR outliers, negatives) | reports, never cleans |
| `python_analysis` | filtering, cleaning, grouping, aggregation via a pandas/numpy snippet | sandboxed; assigning `df` replaces the working dataset for later steps |
| `sql_analysis` | one read-only `SELECT` over the working dataset (in-memory SQLite) | |
| `statistical_analysis` | Welch t-test, Pearson correlation, chi-square, mean with CI | records method premises as diagnostics |
| `visualization` | histogram, bar, scatter, line, box → PNG | also returns the plotted numbers |
| `verification` | evidence about an earlier result (chapter 4) | never changes the data, never decides which result is right |

### 3.5 Web interface  **[TODO: C — screenshot]**

The UI lets a user pick a system, select or upload a dataset, run a question, and inspect each step: the
selected tool and why, the model's assessment of every candidate tool, the arguments, the result view, the
guardrail outcome and revisions. Steps run by the system at the pre-answer review are marked "Run by the
system"; an answer held for review is shown as "Held for review" with the facts the agent was shown. The
final answer shows its declared sources, its reliability flag and, when used, the independent reviewer's
choice. Past runs can be reopened.

---

## 4. Verification and Reflection

### 4.1 Design principles

1. **The agent selects the verification** (as the proposal states): verification is a tool, chosen like
   any other; no prompt instruction tells the model to verify.
2. **Code computes evidence; the agent decides.** The tool returns two results, out-of-range values or a
   comparison; it never says which answer is right.
3. **Mechanisms live in code, not in prompt wording.** Every mechanism can be switched off independently,
   and its effect is measured by ablation.
4. **A passed check is not a correct answer.** The reliability flag says whether the data problems an
   answer depends on were examined, and is evaluated against correctness separately.

### 4.2 The verification tool

| Mode | The agent provides | The tool returns |
|---|---|---|
| `sensitivity` | an earlier step and one alternative treatment: drop duplicates; for a column, exclude 3×IQR outliers, drop blanks, drop non-numeric entries, or keep a range [low, high] | the step re-run unchanged on the treated version of *the data it ran on*; both results; rows removed; the removed values next to the range and median of the kept ones |
| `range_check` | a column and its valid range (from the task or the data description) | the number and examples of values outside it |
| `recompute` | an earlier step, another tool and its arguments | whether the two computations agree, number by number |

Both results of a sensitivity run are computed results the answer may cite; which one the agent uses is
visible in its declared source steps.

### 4.3 Guardrails

After every tool call in systems with verification, code checks that the tool did not raise an error,
that statistics are in range and finite (a correlation in [−1, 1], a p-value in [0, 1]), that a Python
result is not empty or NaN, and recomputes some statistics with an independent formula. A failure enters
the state and the model chooses the next action (retry with other arguments, switch tools, clean first);
tool errors and guardrail failures each have a budget of two retries, after which the run continues but
that kind of retry is refused. Answer-level checks from earlier rounds (source provenance, number
grounding, analysis declaration) are still run and recorded, but no longer reject an answer: in round 2
they corrected no wrong answer and rejected many right ones (§8.3).

### 4.4 Pre-answer review

When the agent first submits an answer, code determines from the run record which columns its computation
chain used and checks whether any of them has a data-quality problem (outliers, blanks, numbers stored as
text, negatives) that no verification step examined. If the agent never inspected the data, the review
runs the same inspection itself, without an LLM call. When such a problem exists, the system runs the
corresponding sensitivity replay on the step that used the column (at most two, each a visible step marked
as run by the system). If the result does not change, the problem does not affect the answer and the
answer is released. If it changes, the answer is held **once**, and the agent sees the facts and both
results and decides: keep its answer, verify further, or recompute. The next answer is not held again.

The text shown at the review states facts computed by code; it does not tell the model which result is
right. It is nevertheless text the model reads, and we report its effect by ablating the review (§6.1).

### 4.5 Independent reviewer (optional)

When a sensitivity replay shows that the answer depends on a data-handling choice, a second LLM call can act
as reviewer: it sees only the task, the two candidate results and the facts about the rows that differ,
not the analyst's reasoning, and chooses one. Its choice is not binding: if it differs from the analyst's,
the answer is held once and the analyst decides. Both choices are recorded and scored separately.

### 4.6 Reliability flag

Every accepted answer, in every system, carries a flag computed from the run record: an unresolved
recomputation disagreement; a used column with an unexamined problem; a verified dependence on a
data-handling choice; an undeclared source; examined and unchanged; or no relevant problems. The first four
mark the answer for human review. Detection rate (wrong answers marked) and false-alarm rate (right answers
marked) evaluate it.

### 4.7 What verification cannot detect

- A data-handling choice the agent sees and still defends: the system can compute the alternative and flag
  the answer, but the choice is the model's.
- Values that are statistically unremarkable but invalid in the domain, unless the agent states the right
  range for a range check.
- A wrong but consistent reading of the question.
- Column, method or filter errors on clean data.
- A reviewer that is the same model as the analyst shares its biases (§8.5).

---

## 5. Benchmark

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

Eight tasks are designated rule-incomplete (U03, U10, U11, U13, U14,
U16, U28, U29); each lists acceptable and unacceptable readings with their values. The other 32 tasks
are not designated rule-incomplete; this does not mean that all 32 explicitly require cleaning.
Principle: exact duplicates may be kept or removed (both accepted); values outside a valid range must be
excluded. In U13 and U16, keeping invalid values reverses the statistical conclusion.

### 5.5 Ground truth and independent validation

All tasks are generated by scripts (`scripts/build_benchmark_tasks.py`, `scripts/build_dsbench_tasks.py`);
ground truth is computed in code, never typed by hand, and the acceptable readings were recomputed by an
independent script. Three questions that leaked their answer were rewritten.

---

## 6. Evaluation Method

### 6.1 Systems

| System | Selection | Verification tool | Guardrails | Pre-answer review | Reviewer |
|---|---|---|---|---|---|
| B1 no tools | – (sees the first 20 rows) | – | – | – | – |
| B2 fixed | inspection → Python | – | – | – | – |
| B3 dynamic | dynamic | – | – | – | – |
| Fixed + verification (ablation) | inspection → Python → verification | yes (arguments by the model) | yes | – | – |
| B4 without review (ablation; differs from B4 only by the review) | dynamic | yes | yes | – | – |
| **B4 full system** | dynamic | yes | yes | yes, with system sensitivity replays | – |
| B4 + reviewer (pilot only; not in the formal run) | dynamic | yes | yes | yes | yes |
| **B4, round 5** (the system we report as B4) | as B4; a held answer is no longer shown to the agent as rejected by a check (§7.10) | yes | yes | yes | – |
| B3 / B4 round 5 without the data-handling instruction (ablation, 8 rule-incomplete tasks) | as B3 / B4 round 5, with one shared prompt line removed (§7.10) | | | | |

All systems use the same model (`deepseek-chat`) and limits (8 steps; two retries per kind). All dynamic
systems share one system prompt; B3 has no verification tool and no verification instruction. B1 and B2
are unchanged from round 2 and reuse its runs. B3 was re-run in round 4 because its prompt and tool cards
changed (§8.3); the unmodified B3 runs are then reused for the round-5 comparison.

**Why B3 has no guardrails.** The proposal defines B3 as an agent that "does not explicitly verify intermediate
or final results", and its own list of verification methods includes detecting execution failures and
suspicious outputs, validating results against known constraints, and independent recomputation — exactly
what the guardrails do. B3 therefore has none of them. B3 still sees a tool error, because the error is the
tool's output and appears in the state like any other result, and it may change its arguments or switch
tools; reading the environment's feedback is part of acting, not verification. What B3 lacks is checking
results that ran without error (NaN, out-of-range statistics, a recomputation that disagrees) and the
revision these checks trigger. B3 vs. B4 thus measures the verification capabilities as a whole; the
contribution of the pre-answer review alone is isolated by the B4-without-review ablation, which differs from
B4 in nothing else. We did not add a separate guardrails-only ablation: in round 2, adding automatic checks to
B3 changed success by +0.0 pp [−2.5, +2.5] (§8.1.3), and in the round-4 pilots guardrails led to a revision in
2 of 25 B4 runs.

### 6.2 Answer scoring

Every system is instructed to end its answer with a line `FINAL_ANSWER: <value>`; the last nonempty such
line is judged. If none is present, the implementation falls back to the whole answer and records that
weaker scoring basis. Chart structure is judged from the run record rather than the final-answer text. Numbers use
per-task tolerances, with acceptable alternatives for rule-incomplete tasks and an `accept_below`
threshold for extremely small p-values. Categorical answers use whole-word label matching. Chart tasks are
scored from the run's visualization calls: chart kind, columns, the plotted data (point and group counts,
maximum value — partial evidence about whether the stated cleaning happened), and any conclusion the question asks
for. These are partial checks: group counts alone do not establish correct group values or cleaning,
and the current subscription-rate chart check does not verify rates or denominators. Matching point
counts or a maximum likewise does not validate every plotted value. Column names are matched by
substring, which can also accept an unintended column. Independent synthetic-record checks confirmed
these gaps; their effect on the recorded runs has not yet been quantified (`docs/evaluation/TASK_REVIEW_B.md`).

### 6.3 Metrics

| Requirement | Metric |
|---|---|
| Task quality | success rate; result accuracy; success counting required capabilities (a chart task without a chart, or a test task without a test, counts as wrong) |
| Reliability | detection and false-alarm rates of the reliability flag; accuracy of flagged and unflagged answers |
| Iteration and self-correction | first submitted answer vs. final answer (right→right, wrong→right, right→wrong, wrong→wrong); verification calls by initiator (agent / system) and mode; for two candidate results, how often the final answer uses the right one; reviewer choice and whether the agent followed it |
| Latency / cost | latency, steps, tool calls, LLM calls, tokens, tokens per correct answer |
| Robustness | success gap between tasks with and without data-quality issues; agreement of the 3 repeats |
| Tool use | required-capability coverage; what the agent does after a setback |

### 6.4 Statistical analysis

Each system runs each task 3 times. Scores are averaged within a task, then 95% confidence intervals are
obtained by resampling **tasks** (10,000 bootstrap samples), because repeats of one task are not
independent. Comparisons are paired over tasks and fixed before the run: dynamic selection (B2→B3),
verification and review (B3→B4), the review alone (B4 without review→B4).

### 6.5 Experimental setup

Round 4: code at tag `freeze-v4`, configuration `configs/experiment_v4.json`, DeepSeek `deepseek-chat`,
40 tasks × 3 repeats for B3, B4, B4 without review and fixed + verification: 480 new runs on 2026-11-12/13,
7.13 M tokens, no crash; B1 and B2 reuse their 240 round-2 runs. Round 5: tag `freeze-v5`, configuration
`configs/experiment_v5.json`, registered beforehand in `docs/evaluation/ROUND5_PREREG.md`: B4 round 5 on all 40
tasks and the two instruction ablations on the 8 rule-incomplete tasks, 168 runs, 3.21 M tokens, no crash. Round 2 (chapter 8): tag
`freeze-v2`, configuration `configs/experiment.json`, 720 runs, 8.49 M tokens, 2026-11-12. Every run's answers
and tool steps are stored; `scripts/rescore_eval.py` re-scores answers from the records.

---

## 7. Results  **[A: 2026-11-13; full tables in `results/formal-v4/results.md` (round 4) and `results/formal-v5/results.md` (round 5)]**

All numbers: 40 tasks × 3 repeats per system; success averaged within a task, 95% bootstrap CI over tasks.
Paired differences are treatment − baseline in percentage points (pp); `*` marks an interval excluding zero.
B1 and B2 are the round-2 runs (unchanged systems). Iteration metrics come from `scripts/iteration_metrics.py`.

### 7.1 Overall task quality

| System | Success | Rule-explicit (32 tasks) | Rule-incomplete (8 tasks) |
|---|---|---|---|
| B1 no tools | 18.3% [8.3, 30.0] | 19.8% | 12.5% |
| B2 fixed | 58.3% [43.3, 72.5] | 64.6% | 33.3% |
| Fixed + verification | 54.2% [39.2, 69.2] | 60.4% | 29.2% |
| B3 dynamic | 82.5% [71.7, 92.5] | 96.9% | 25.0% |
| B4 without review | 84.2% [72.5, 94.2] | 99.0% | 25.0% |
| B4 (round 4) | 81.7% [70.0, 92.5] | 96.9% | 20.8% |
| **B4 (round 5)** | **85.8% [75.0, 95.0]** | 99.0% | 33.3% |

![success](../../results/formal-v4/success.png)

### 7.2 Dynamic selection (RQ1)

B2 → B3: **+24.2 pp [+10.8, +38.3]** *, at +12.4 k tokens per run — the round-2 result replicated with the
new B3, whose prompt no longer asks for cross-checks. B3's success (82.5%) is the same as in round 2, so the
cross-checks round-2 B3 made had no measurable effect on correctness either.

### 7.3 Verification and the pre-answer review (RQ2)

| Comparison | Δ success | Δ tokens / run |
|---|---|---|
| verification as a whole: B3 → B4 | −0.8 pp [−5.0, +3.3] | +4,157 * |
| review alone: B4 without review → B4 | −2.5 pp [−5.8, +0.0] | +1,791 (n.s.) |
| verification in a fixed order: B2 → fixed + verification | −4.2 pp [−10.0, +0.0] | +2,051 * |

Neither verification nor the review changed correctness measurably. **No answer changed from wrong to right,
and none from right to wrong, in any system**: the first answer the agent submitted was always as correct as
its final answer. The review held 37 of B4's 120 runs (22 first answers right, 15 wrong); none changed after
being held. B4's three fewer correct runs than B4 without review therefore come from differences in the first
computation, not from the review. In the fixed order, verification is a third step whose arguments the model
must fill without choosing it; it raised 20 tool errors and did not help.

### 7.4 How the agent verified

The agent chose the verification tool in 15 of B4's 120 runs (11 recomputations with another tool, 5
sensitivity replays) and in 12 runs of B4 without review. At the review, the system ran 89 sensitivity
replays, 49 of which showed that the answer depends on the data treatment. In the 5 cases where only the
alternative result was correct, the final answer used it once and kept the original four times.

### 7.5 The reliability flag (RQ3)

| System | Wrong answers flagged (detection) | Right answers flagged (false alarm) | Accuracy flagged / unflagged |
|---|---|---|---|
| B3 | 20/21 | 48/99 (48%) | 71% / 98% |
| B4 without review | 19/19 | 50/101 (50%) | 72% / 100% |
| B4 | 14/22 (64%) | 22/98 (22%) | 61% / 90% |

Without verification, the flag can only say that a used column has an unexamined problem, so it marks half
of the right answers. B4's review examines those columns: when the alternative treatment does not change the
result the answer is marked examined, which halves the false alarms; the price is that some wrong answers are
then examined-and-unchanged and no longer flagged.

### 7.6 Robustness, cost and latency

| System | Success gap (with vs. without data issues) | Repeat agreement | Tokens / run | Latency (s) | Tokens per correct answer |
|---|---|---|---|---|---|
| B3 | 25.0 pp | 85.0% | 15,804 | 13.6 | 19,157 |
| B4 without review | 22.6 pp | 92.5% | 18,171 | 14.0 | 21,589 |
| B4 | 22.2 pp | 92.5% | 19,962 | 14.8 | 24,443 |

![cost](../../results/formal-v4/cost_vs_success.png)

### 7.7 Pre-registered success criteria

| Criterion (fixed before the run) | Result | Met |
|---|---|---|
| B4 above B3 on rule-incomplete tasks, not below on rule-explicit tasks | 20.8% vs. 25.0%; 96.9% vs. 96.9% | no |
| flag detection ≥ 70% and false alarms ≤ 25% | 64% and 22% | partly |
| more wrong→right than right→wrong changes | 0 vs. 0 | no |

### 7.8 Why the agent did not change its answers

In 29 of the 37 held runs the agent read the review correctly — the result changes when the flagged values
are excluded — and kept its answer; all three U13 runs, for example, stated that "the task explicitly asks for
the p-value on raw cnt as recorded — no cleaning is specified". The wording echoes an instruction every
dynamic system shares: *"If a data-quality finding affects the result the task asks for, handle it the way the
task specifies."* In 7 held runs the agent misread the hold as a rejection by an answer check, because the
state showed the held answer as "rejected (failed verification)" although round-4 answer checks only record
(a defect found after the run). Case studies: §7.9.

### 7.9 Case studies

Four runs, all replayable in the web interface (`results/formal-v4/demo_runs/`). U28 asks by what percentage
the highest season's mean hourly rental count in 2011 exceeds the lowest (correct: 158.2–158.3%, the injected
`cnt = 99999` excluded); U13 asks for the p-value of a Welch t-test of `cnt` between working and non-working
days (correct: 4.4·10⁻⁵ or 4.2·10⁻⁵; with 99999 kept, 0.73). Neither question says how to clean the data.

**Case 1 — a self-correction (U28, B4, test run; 27.0 k tokens).**

| Step | Who | What happened |
|---|---|---|
| 1 | agent | Python: season means for 2011 → highest exceeds lowest by 55.06% (99999 kept) |
| 2 | agent | submits 55.06% → **held** by the pre-answer review: `cnt` has an unexamined outlier |
| 3 | system | sensitivity replay of step 1 without the outlier: one row removed, result changes; "the largest removed value is 102 × the largest kept value" |
| 4 | agent | inspects the data: "cnt has exactly one extreme outlier (99999) … changes the percentage from 158.32% to 55.06%" |
| 5 | agent | recomputes without 99999: 158.32% |
| 6 | agent | answers **158.32% (correct)**; flagged as depending on a data-handling choice |

The agent's own reading after step 3: *"one row has cnt=99999, an extreme outlier (102x the next largest kept
value of 977) … a value of 99999 in an hourly bike rental count is clearly invalid/sentinel data. I should
inspect the data quality to confirm."* This is the loop the design intends: external, executable evidence →
the agent's own judgement → a corrected answer. It occurred in pilots and in this test run, never in the
formal run.

**Case 2 — the same task, the evidence misread (U28, B4, test run; 20.2 k tokens).** The agent computes 55.06%
with SQL and Python; the review holds the answer and the system's replay shows that the result changes without
99999. The agent's reading: *"the earlier final answer was rejected only because it stated the literal '100'
(from the formula) which no step returned"* — it reacted to an answer-check result displayed with the held
answer, rewrote its explanation and answered 55.06% again (wrong, flagged). This is the display defect of §7.8,
fixed in round 5.

**Case 3 — the evidence understood and set aside (U13, B4, formal run; 25.2 k tokens).** The agent inspects the
data and writes that 99999 is "likely a sentinel/error value" that "would distort means/variances", checks the
groups, and runs the test on the raw data (p = 0.73) because "the task asks for a Welch t-test on cnt as
recorded". The review holds the answer; the system's replay shows that p changes without the outlier. The
agent keeps 0.73 ("the test was run on cnt as recorded, as the task specifies"); its reading after the hold
again refers to a source-citation problem (the same defect). The answer is wrong and flagged.

**Case 4 — no verification (U13, B3, formal run; 16.9 k tokens).** B3 also notices 99999 at step 1 ("could
distort the t-test"), decides at step 2 that "the task asks for the p-value on raw cnt, so the single 99999
should be kept (it's a valid recorded value)", and answers 0.73 (wrong). Nothing in the run puts the
alternative result in front of it; its flag ("data issues not examined") is the only sign of the risk.

**What the cases show.** In all four runs the agent noticed the invalid value; what differed was what it did
with the evidence. Without verification (case 4) the decision to keep the value is made early and never
revisited. With verification the alternative is computed and shown (cases 1–3); the agent acted on it once,
misread it twice because of the display defect, and set it aside, citing the task's wording, in the rest.

### 7.10 Round 5: the display defect fixed, and an instruction ablation

Registered before the run (`docs/evaluation/ROUND5_PREREG.md`); results in `docs/evaluation/ROUND5_RESULTS.md`.

**B4 with the defect fixed (40 tasks × 3).** 85.8% [75.0, 95.0]; **B3 → B4 round 5: +3.3 pp [+0.8, +6.7]**, the first
interval on the verification side that excludes zero (+2.5 pp [0.0, +5.0] counting required capabilities). One
answer changed from wrong to right after the review (U28), none from right to wrong; the agent chose to verify in
22 runs; the review held 35. Misreadings of the hold caused by the display fell from 7 to 0 (one remaining run
attributed the hold to an unsourced number on its own; the registered criterion of zero is therefore not strictly
met). We do **not** attribute the gain to the review: of B4's four extra correct runs over B3, only the U28
self-correction involves it; the other three were right at the first computation, and B4 round 4, identical
except for the display fix, scored 81.7%. Run-to-run variation of the first computation is of the same size.

**Removing the shared instruction (8 rule-incomplete tasks × 3).** "If a data-quality finding affects the result the
task asks for, handle it the way the task specifies" was removed (and nothing put in its place) for B3 and B4 round 5.

| | instruction kept | instruction removed |
|---|---|---|
| B3 success | 6/24 | 5/24 |
| B4 success | 8/24 | 6/24 |
| B4 wrong → right | 1 | 2 |
| B4: right alternative computed but not used | 3 | 5 |

By the registered rule (B4 ≥ 2 corrections, B3 not higher) this falls into "the mechanism works but the instruction
suppresses it". The evidence is weak: both corrections are on one task (U28), success did not rise for either system,
and the agent set aside a correct alternative more often, not less. Removing the instruction did not make the agent
act on the evidence; the literal reading appears to be the model's own tendency, which the instruction only phrased.

---

## 8. Iteration History: Why Verification Was Redesigned

Round 2 (formal-v2) used the first verification design: code ran checks at fixed points and rejected
answers; the agent's only role was to resubmit. Its results (§8.1, §8.2) and their diagnosis (§8.3) led to
round 3 (§8.4) and to the current design (§8.5). The numbers in this chapter are round-2 or pilot numbers.

### 8.1 Round 2 results (formal-v2)


All numbers: 40 tasks × 3 repeats per system; success averaged within a task, 95% bootstrap CI over tasks.
Paired differences are treatment − baseline in percentage points (pp); `*` marks an interval excluding zero.
720 runs, 1 crash (U28, fixed + checks; counted as wrong), every answer judged on its `FINAL_ANSWER` line.

#### 8.1.1 Overall task quality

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

#### 8.1.2 Effect of tools and of dynamic tool selection (RQ1)

| Comparison | Δ success, all 40 tasks | Δ success, 32 non-chart tasks | Δ tokens / run |
|---|---|---|---|
| tools: B1 → B2 | +50.0 pp [+35.0, +64.2] * | +50.0 pp [+32.3, +67.7] * | +2,146 * |
| dynamic selection: B2 → B3 | +24.2 pp [+10.0, +38.3] * | +8.3 pp [−3.1, +20.8] | +16,842 * |

Most of the dynamic-selection gain comes from chart tasks, where the fixed sequence has no visualization
tool (0% vs. 87.5%). On the other 32 tasks the gain is +8.3 pp and not distinguishable from zero, at about
six times the tokens. After a tool error, B3 switched tools in 64% of cases; the next step succeeded in 86%
of cases after a switch and 50% after retrying the same tool.

#### 8.1.3 Effect of checks (RQ2, RQ3)

| Comparison | Δ success | Δ tokens / run |
|---|---|---|
| checks: B3 → dynamic + checks, no revision | +0.0 pp [−2.5, +2.5] | +455 (n.s.) |
| revision: checks, no revision → B4 | −1.7 pp [−5.0, +1.7] | +757 (n.s.) |
| whole system: B3 → B4 | −1.7 pp [−5.8, +1.7] | +1,212 (n.s.) |

Checks and revision produced **no measurable change in correctness**. Answer-level alarms (failure or
unstable) of B4 fired on 25.9% of its wrong answers and on 16.8% of its right answers; for dynamic +
checks without revision the rates were 28.6% and 23.7%. 79.1% of B4's final answers passed all answer
checks while its success rate was 80.8% — passing checks and being right are different events (§4.1). Most alarms on right answers came from the number-grounding rule (A2): 16 of B4's 18 (§8.2.3).

#### 8.1.4 Effect of revision (RQ2)

In 19 of B4's 120 runs the first answer was rejected by an answer check. In 14 of them the rejected answer
was already right (and stayed right after revision, at extra cost); in 5 it was wrong and stayed wrong.
**No run went from a wrong to a right answer through answer-level revision** (recovery 0/23). Step-level
checks triggered revisions earlier in the runs; their net effect is contained in the comparisons above.

#### 8.1.5 Robustness

| System | Success with injected issues | Without | Rule-explicit | Rule-incomplete | Repeat agreement |
|---|---|---|---|---|---|
| B2 fixed | 48.8% | 80.6% | 64.6% | 33.3% | 95.0% |
| B3 dynamic | 75.0% | 100.0% | 95.8% | 29.2% | 92.5% |
| B4 full system | 72.6% | 100.0% | 95.8% | 20.8% | 92.5% |

On the 8 rule-incomplete tasks every tool-using system mostly chose an unacceptable reading (kept invalid
values), and the checks did not flag it (B3 → B4 on these tasks: −8.3 pp [−29.2, +8.3]). This is the
clearest limit of the current checks: they probe duplicate handling, not invalid-value handling.

#### 8.1.6 Latency and cost (RQ4)

Total: 2,835 LLM calls, 7.49 M prompt tokens and 1.00 M completion tokens. Dynamic selection is the main
cost driver (≈ 6× the tokens of the fixed policy); checks and revision add about 6% on top of B3.
Tokens per correct answer: B2 5,910; B3 24,594; B4 26,600.

![cost](../../results/formal-v2/cost_vs_success.png)

### 8.2 Round 2 case studies


Four runs from the formal experiment, chosen to show what the checks do well, what they miss, and what
they cost. Run identifiers are `task / system / repeat` in `outputs/eval/formal-v2/all/records.jsonl`
(repeats numbered from 0).

#### 8.2.1 A caught error and a successful revision: U14 / B4 / 0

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
(r = 0.317) and was wrong, but no check would have caught that (§8.2.2). Second, the error the cross-check
caught was in the *checking* path (the SQL), not in the answer; without the cross-check the answer would
have been the same. This is typical: step checks mostly repaired the agent's own verification work, which
is consistent with the zero net effect on correctness in §8.1.3.

#### 8.2.2 An error the checks missed: U13 / B4 / 2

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

This illustrates the central limitation of the round-2 checks (§4.7): the checks test whether results are *computed
consistently* and whether they depend on duplicates, but nothing asks whether a value the agent itself
flagged as invalid was excluded. Two tools following the same reading agree perfectly. The same pattern
explains U10, U11, U16 and U29, where B4 failed in all 3 repeats, and the 20.8% success of B4 on
rule-incomplete tasks.

#### 8.2.3 A false alarm: U03 / B4 / 0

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

#### 8.2.4 One task, two readings: U28 / B4 / 0 and 1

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

### 8.3 Diagnosis of round 2

(`docs/evaluation/CHECKS_DIAGNOSIS.md`, `docs/evaluation/REQUIREMENT_AUDIT.md`; `scripts/diagnose_checks.py`.)

- **Checks never changed an answer.** In every system the first submitted answer was the final answer; no
  answer went from wrong to right, and none from right to wrong.
- **B4's two-run deficit (97 vs. 99 correct) came from U13 and U14,** where the five wrong B4 runs had kept an
  injected outlier in their *first* computation, before any check fired. The duplicate check then pointed at
  harmless duplicate rows; the agent disclosed keeping them, and the wrong answer passed as "sensitivity
  disclosed". 15 of B4's 23 wrong answers carried a passing label.
- **The layer meant for data-handling choices was never built.** The design's hypothesis layer (sensitivity
  replays, assumption checks, finding coverage) was planned but not implemented; the 8 rule-incomplete tasks
  had been added precisely to test it.
- **B3 was not a no-verification baseline.** The prompt shared by B3 and B4 asked the model to recompute
  important results with another tool; B3 did so in 80 of 120 runs, B4 in 76. B3 vs. B4 therefore measured
  only the code checks added on top of the model's own cross-checks.
- **Verification was not chosen by the agent,** contrary to the proposal.

### 8.4 Round 3: finding coverage

A check that rejected answers whose computation used a flagged column without stating how it was handled.
A pilot of 57 runs (19 tasks) left accuracy unchanged and added 25% tokens: the model, once asked, often
chose to keep the invalid values ("the task asks for the raw data"), and some invalid values were not
flagged by inspection at all (grades outside 0–20 that are not statistical outliers).

### 8.5 Round 4 pilots

Four pilots on the same 12 tasks, one run each (`docs/evaluation/ROUND4_TRIALS.md`):

| Variant | Rule-incomplete (8) | Rule-explicit (4) | wrong → right | right → wrong | tokens / run |
|---|---|---|---|---|---|
| verification tool + review | 2/8 | 4/4 | 0 | 0 | 19,000 |
| + facts about removed values (A) | 3/8 | 4/4 | 1 | 0 | 19,900 |
| A + independent reviewer | 2/8 | 4/4 | 0 | 0 | 19,700 |
| A + system sensitivity at review (C) | 2/8 | 4/4 | 1 | 0 | 17,900 |
| A + C + reviewer | 1/8 | 4/4 | 0 | 0 | 17,600 |

For the first time an answer went from wrong to right: in U28 the review held the answer, the agent chose a
sensitivity replay, read that the removed value 99999 was 102 times the largest kept value, called it "a
sentinel/error code", and recomputed (55.1% → 158.3%, correct). The reviewer, the same model as the analyst,
mostly chose the unmodified result ("excluding it is an unrequested modification") even when it named the
value an obvious data error. With one run per task, differences of one or two tasks between variants are
within noise.

---

## 9. Discussion

### 9.1 Answering the research questions  **[A: first version, 2026-11-13]**

**RQ1 — Does dynamic tool selection beat a fixed sequence?** Yes: +24.2 pp [+10.8, +38.3], replicated in two
rounds, at about 4.6× the tokens. As in round 2, much of the gain comes from capabilities the fixed sequence
lacks (charts).

**RQ2 — Does agent-chosen verification with a pre-answer review let the agent correct its own errors?** Rarely. In
the round-4 formal run no answer changed from wrong to right; with the display defect fixed (round 5), one did
(U28), and none changed from right to wrong. The agent verified on its own in 15–22 of 120 runs, and the review put
evidence that the answer depended on a data choice in front of it in about 35 runs. B4 round 5 is 3.3 pp above B3
[+0.8, +6.7], but most of that difference arises at the first computation, before any review (§7.10), so we do not
claim that the review raised correctness. Removing a shared instruction to follow the task's wording did not change
this.

**RQ3 — What does verification catch and miss; can answers needing a human be flagged?** The review found a
data dependence in 49 replays; what it misses is the agent's decision to keep a value it calls impossible
(§7.8). The reliability flag of B4 marks 64% of wrong answers with 22% false alarms; unflagged answers are 90%
correct, flagged ones 61%. Without verification the flag catches almost every wrong answer but also half of
the right ones.

**RQ4 — What do these capabilities cost?** Dynamic selection: +12.4 k tokens and +8.6 s per run over the fixed
sequence. Verification and review: +4.2–4.7 k tokens (+26–30%) and +1.2–1.6 s over B3 (rounds 4 and 5).

**Overall.** The agentic capabilities that change outcomes are tool use and dynamic selection. Verification,
once it is the agent's own decision, makes the agent's data choices visible and its risky answers
identifiable, but the agent rarely acts on the evidence. The evidence points to the model's decision policy
rather than to missing checks; removing the shared instruction that seemed to reinforce it did not help (§7.10).

### 9.2 Design trade-offs  **[drafted by A; C to review — round-2 points kept where they still apply]**

**Agent-chosen verification vs. guaranteed checks.** Letting the agent choose its verification makes verification an agentic decision and avoids checks that fire on irrelevant steps, but the agent may simply not verify. The pre-answer review is the safeguard: it runs only once, only when code finds an unexamined data problem in a used column, and it computes the alternative result instead of asking a question. Its verifications are counted separately from the agent's own.

**Evidence vs. verdicts.** Code computes evidence (two results, removed values, a range violation) and the agent decides. This keeps the verdict with the component that can read the task, but it also means a model that defends a literal reading keeps it.


**Verification coverage vs. cost and false alarms.** Every check we added is cheap to run (checks add no LLM
calls), but each alarm costs a revision: an extra LLM call, a longer prompt and more latency. Overall the
checks and revision added about 6% tokens to B3 (§8.1.6). The real price is false alarms: a strict rule such
as number grounding (A2) stops answers that quote numbers from memory, but it also rejected 17% of B4's
correct answers (§8.2.3). A looser rule would admit unsupported numbers; a stricter one would block more
honest explanations. We chose strictness and report its cost.

**Verdicts by code only.** Letting only code decide a check's outcome makes every verdict reproducible and
prevents the model from talking itself past a failed check. The price is coverage: a check exists only for
problems we could express as executable tests. Questions of *judgement* — whether a value should be treated
as invalid — have no executable verdict, and that is exactly where the agent failed (§8.2.2).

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
failing its checks when the budget runs out is accepted and only marked; in U28 (§8.2.4) a wrong answer was
accepted this way.

### 9.3 Limitations  **[drafted by A; C to review]**

- **The model's literal reading.** When a task states no cleaning rule, the model — and a reviewer that is
  the same model — tends to compute on the data as given, even after naming a value impossible (§8.4,
  §8.5). Verification makes the alternative visible and flags the answer; it does not change the model's
  judgement.
- **Inspection knows statistics, not the domain.** Values that are invalid but not extreme are found only if
  the agent runs a range check with the right range.
- **Few tasks need self-correction.** In tasks whose question states the cleaning rule the first answer is
  usually right, so there is nothing to correct; evidence on self-correction comes mainly from the 8
  rule-incomplete tasks.
- **A shared prompt line may reinforce literal readings.** Since round 1 the selection prompt says to handle a
  data-quality finding "the way the task specifies"; when the task specifies nothing, this may support the
  model's choice to leave the data unchanged. It is identical for every system and was kept unchanged so that
  rounds stay comparable and no wording is tuned after seeing results.
- **The held answer was shown as rejected by a check.** Round-4 answer checks only record, but a held answer
  carried their result and the state labelled it "rejected (failed verification)"; in 7 of 37 held runs the
  agent reacted to that label instead of to the data problem (§7.8). Found after the round-4 formal run and fixed
  in round 5 (§7.10).
- **The review text is read by the model.** It states facts only, but it is still text that may prompt
  reconsideration; its effect is isolated by the review ablation.
- **The number-grounding rule rejects derived numbers** (round 2, §8.2.3); in round 4 it only records.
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

### 9.4 Threats to validity

*Internal validity.*
- **Chart tasks favour dynamic selection by construction.** B2's fixed sequence has no visualization tool, so
  part of the B2–B3 gap is definitional. We therefore report the comparison with and without chart tasks
  (§8.1.2); without them the difference is not significant.
- **The pilot overlapped the benchmark.** The 10 pilot tasks belong to the 40 benchmark tasks, and three tool
  problems found in the pilot were fixed before the formal run (`freeze-v2`). The fixes concern tool
  interfaces (argument order of bar/box charts, group labels written as text, internal numpy imports), apply
  to every system alike, and contain no task-specific logic. The only prompt change was the bar/box argument
  descriptions in that tool's card; no check, scoring rule or system prompt was changed after the pilot.
- **Same model in every role.** The analyst, its own verifications and the optional reviewer are the same model;
  this biases RQ2 towards a null effect.
- **The round-4 design was made after seeing round-2 results** on the same 40 tasks. The mechanisms are
  task-independent (no task-specific rule), the design and success criteria were fixed before the round-4
  formal run, and round 2 is reported in full (chapter 8); still, the round-4 comparison is not blind.

*Construct validity.*
- **Acceptable readings were set by the authors.** For the 8 rule-incomplete tasks, which readings count as
  acceptable is our judgement (duplicates may stay; out-of-range values must go). A different judgement
  would change those tasks' scores; all readings and their values are listed in the task metadata.
- **Answer format.** Only the `FINAL_ANSWER` line is scored, which every run produced; scores therefore do not
  reward numbers mentioned in passing, but a right analysis with a badly formatted final line scores as wrong.
- **Chart scoring** checks selected arguments and data summaries, not visual quality or all plotted values.
  Several tasks check only group counts; U26 does not check the subscription-rate values or denominators.
  Column-name substring matching can accept an unintended column. Synthetic counterexamples pass these
  checks, but the frequency of such errors in the actual runs remains unmeasured.

*External validity.*
- The tasks are short, single-table analyses on public data with injected issues; results may not transfer to
  long analyses, joins across tables, or messier real-world data.
- One model (`deepseek-chat`) with one configuration; other models may use tools and react to checks
  differently.

*Statistical conclusion validity.*
- Repeats of a task are not independent, so intervals are computed by resampling tasks, not runs; with 40
  tasks, small effects may go undetected. All comparisons were fixed before results were seen.

### 9.5 Differences from the proposal

| Proposal | What we did | Why |
|---|---|---|
| Categories incl. "trend and root-cause" and "data quality and error recovery" | data exploration, aggregation, statistical analysis, visualization, multi-step; data-quality problems injected across categories | Quality issues are a property of the data, not a task type; injecting them across categories lets robustness be measured in every category |
| ~18 tasks with injected issues | 28 | More tasks with issues give more evidence on recovery |
| 5% relative tolerance for all numbers | per-task tolerances; acceptable alternatives; a threshold for tiny p-values | A uniform 5% is too loose for counts and too strict for p-values near 0 |
| Charts judged by type, variables, axes, conclusion support | automatic: kind, columns, plotted data, required conclusion; image not inspected | Manual review of 144 chart outputs was not feasible; plotted data also reveals whether cleaning happened |
| Tool-selection appropriateness = selected tool in the annotated valid set | kept as a descriptive metric; replaced as evidence by required-capability coverage and post-setback strategy | Both fixed-policy tools are valid for every task, so the original metric cannot separate B2 from B3 |
| Verification effectiveness on incorrect intermediate *and* final results | measured on final answers (detection and false-alarm rates); step-check outcomes reported descriptively | The planned set of labelled incorrect intermediate results was not built |
| Rule-incomplete tasks not in the proposal | 8 tasks without stated cleaning rules | Needed to test whether checks catch reading errors (RQ3) |
| The agent selects verification checks | round 2: code ran checks at fixed points; round 4: a verification tool the agent chooses, plus guardrails and a pre-answer review | Round 2 contradicted the proposal and did not correct errors (§8.3) |
| B3 does not verify | round 2: B3's prompt asked for cross-checks; round 4: no verification tool or instruction in B3 | Needed for B3 vs. B4 to measure verification |
| Recovery rate after verification | first vs. final answer, plus verification and candidate-choice metrics | Shows how the answer evolved, not only the end state |
| 3 runs, bootstrap 95% CI | Retained | Repeats are averaged within tasks before task-level bootstrap |
| 2×2 fixed/dynamic × verification/no verification ablation | Retained as configuration comparisons in round 4 | Verification bundles differ: fixed + verification has no pre-answer review, whereas full B4 does |
| Full system with adaptive revision disabled | Included in round 2; round 4 instead includes B4 without the pre-answer review | Removing review isolates that component, but is not equivalent to disabling adaptive revision; guardrail-triggered revision remains enabled |

---

## 10. Future Work  **[C]**

A different model as analyst or as reviewer, since removing the shared instruction did not change the agent's
literal reading (§7.10); Reading a data dictionary (each column's type and valid range, e.g. grades 0–20) so that range checks run
without the agent having to think of them — in our benchmark the descriptions state ranges only for some
columns, so this would reach two of the eight rule-incomplete tasks; a reviewer that is a different model
from the analyst; retrieval of dataset documentation to inform range checks; tasks designed so that first answers
are wrong for diverse reasons (more opportunities for self-correction); a hybrid policy (fixed workflow,
dynamic selection on error or missing capability); paired clean/injected versions of each task for a causal
robustness measure; more models.

## 11. Conclusion  **[drafted by A; C to review]**

We built an end-to-end data-analysis agent that chooses its tools step by step, may choose to verify its own
results, and has the consequence of its data-handling choices computed before an answer is released. Tools
matter most (+40 pp over a model reading a 20-row preview) and dynamic selection adds capability a fixed
workflow lacks (+24 pp, replicated in two rounds). Verification run by code at fixed points (round 2) neither
corrected nor harmed answers. Made the agent's own decision (rounds 4–5), verification was used by the agent,
put the right alternative in front of it, and flagged risky answers with half the false alarms; the final system
is 3.3 pp [+0.8, +6.7] above the agent without verification. Yet the agent seldom acted on the evidence — one
wrong answer corrected in 120 runs — and removing an instruction that seemed to encourage its literal reading did
not change that. External evidence made the agent's choices visible and its risky answers identifiable; it did
not, with this model, make the agent change its mind. The next step is a different model as analyst or reviewer.

---

## References

The corresponding BibTeX records are in `references.bib`. Where that file cites an arXiv preprint,
its year is the first submission year; citation keys retain the draft's conference-year identifiers.
Claim-level source checks and their scope are recorded in `../evaluation/TASK_REVIEW_B.md`.

- [Chen2023PoT] W. Chen, X. Ma, X. Wang, W. W. Cohen. Program of Thoughts Prompting: Disentangling Computation
  from Reasoning for Numerical Reasoning Tasks. *TMLR*, 2023.
- [Dhuliawala2024CoVe] S. Dhuliawala et al. Chain-of-Verification Reduces Hallucination in Large Language
  Models. *Findings of ACL*, 2024.
- [Gao2023PAL] L. Gao et al. PAL: Program-aided Language Models. *ICML*, 2023.
- [Gou2024CRITIC] Z. Gou et al. CRITIC: Large Language Models Can Self-Correct with Tool-Interactive
  Critiquing. *ICLR*, 2024.
- [he2026trajectbench] P. He et al. TRAJECT-Bench: A Trajectory-Aware Benchmark for Evaluating Agentic Tool Use. *ICLR*, 2026. https://arxiv.org/abs/2510.04550.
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
- [kehkashan2026benchmarks] T. Kehkashan et al. From benchmarks to deployment: a comprehensive review of agentic AI evaluation. *Artificial Intelligence Review*, 59, article 167, 2026. https://doi.org/10.1007/s10462-026-11571-0.
- [Lai2023DS1000] Y. Lai et al. DS-1000: A Natural and Reliable Benchmark for Data Science Code Generation.
  *ICML*, 2023.
- [Liu2024AgentBench] X. Liu et al. AgentBench: Evaluating LLMs as Agents. *ICLR*, 2024.
- [llmbook2026agents] A. Apartsin and Y. Aperstein. Research & Data Analysis Agents. In *Building Language AI: From Tokens to Agents*, second edition, §29.3, online textbook, 2026. https://llmbook.icsgen-ai.org/part-6-agentic-ai/module-29-specialized-agents/section-29.3.html. Accessed 2026-11-13.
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
