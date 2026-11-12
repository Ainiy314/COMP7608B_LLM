# Presentation draft: slide outline and demo script

**Draft by A (2026-11-12) for C.** The presentation format and length are not announced yet (TBA); this draft
assumes **about 10 minutes + Q&A** and 13 slides. Adjust the timing when the format is known. Every number
comes from `results/formal-v2/results.md` or `docs/report/REPORT_DRAFT.md`; if you change a number, check it there.
Slides in English (the report is in English); speaker notes are short so that any of us can present.

Who presents what (suggestion): A — results (slides 8–11); B — benchmark and evaluation (6–7);
C — problem, system and demo (1–5), conclusion (12–13). Everyone should be able to answer the Q&A list.

---

## Part 1. Slide outline

### Slide 1 — Title (0:15)
**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification**
Group members, COMP7608B, date.

### Slide 2 — The problem (0:45)
- Analysts ask questions about tables in natural language: "Is rental demand different on working days?"
- One prompt cannot compute over 17,000 rows → plausible but invented numbers.
- A fixed workflow cannot adapt to dirty data or unexpected results.
- Errors are silent: nothing tells the user the answer is wrong.

*Notes:* DSBench: the best agent solves 34% of realistic data-analysis tasks. Our question is not "can we
build an agent" but "which of its capabilities actually help, and at what cost".

### Slide 3 — Research questions (0:30)
| | Question |
|---|---|
| RQ1 | Does letting the agent choose its tools beat a fixed workflow? |
| RQ2 | Do executable checks and revision make answers more correct? |
| RQ3 | What do the checks catch, miss and falsely flag? |
| RQ4 | What does each capability cost? |

### Slide 4 — How the agent works (1:00)
Diagram (from report §3.1, C's architecture figure):
`question → understand → [choose tool → run → update state → check step → revise if needed] → answer → check answer`
- 5 tools: inspect data · Python · SQL · statistical tests · charts. One shared working dataset.
- The LLM (DeepSeek) **chooses** each step from an explicit analysis state; code only validates.
- Limits: 8 steps, 2 check-triggered revisions.

### Slide 5 — Checks: verdicts by code, never by the model (1:00)
- After every step: execution status · numeric ranges · independent recomputation · duplicate sensitivity ·
  **cross-tool check** (the same quantity via SQL and Python) · method premises (recorded).
- On every answer: is every number produced by some step? Are the declared source steps sound? Does the
  declared method match what was run?
- Five outcomes: failure · unstable · unable to check · pass · pass with disclosed sensitivity.
- Principle: **passing the checks is not the same as being right** — we report both separately.

### Slide 6 — Benchmark (0:45)
- 40 tasks, 5 categories × 8: exploration, aggregation, statistics, charts, multi-step.
- 10 adapted from DSBench; 30 on 4 public UCI tables (bike rentals, wine, student grades, bank marketing).
- 28 tasks with injected problems: duplicates, missing values, numbers stored as text, outliers (`cnt = 99999`).
- 8 **rule-incomplete** tasks: the question does not say how to clean → does the agent notice?
- All ground truth computed by code and cross-checked by an independent script.

### Slide 7 — Experimental design (0:45)
| System | Tools | Selection | Checks | Revision |
|---|---|---|---|---|
| B1 | none (sees 20 rows) | – | – | – |
| B2 | inspect → Python | fixed | – | – |
| B3 | all 5 | dynamic | – | – |
| B4 (ours) | all 5 | dynamic | ✓ | ✓ |
+ two ablation cells (fixed + checks; dynamic + checks without revision).
- 40 tasks × 6 systems × 3 repeats = **720 runs**, 8.5 M tokens, one model.
- Only the `FINAL_ANSWER:` line is scored; 95% CIs by resampling tasks; comparisons fixed before results.

### Slide 8 — Main result (1:00)
Figure: `results/formal-v2/success.png`.
| System | Success |
|---|---|
| B1 no tools | 8% |
| B2 fixed | 58% |
| B3 dynamic | 83% |
| B4 full system | 81% |

*Notes:* say the three steps out loud: tools +50 points; dynamic selection +24; checks and revision ≈ 0.

### Slide 9 — RQ1: dynamic selection helps, mostly by reaching new capabilities (0:45)
- B2 → B3: **+24 pp** [+10, +38] on all tasks.
- Without the 8 chart tasks (B2 has no chart tool): **+8 pp** [−3, +21], not significant.
- After a tool error, switching tools succeeded 86% of the time vs. 50% when retrying the same tool.
- Cost: ~6× tokens (3.4 k → 20.3 k per run).
Figure: `results/formal-v2/cost_vs_success.png`.

### Slide 10 — RQ2: checks did not change correctness (0:45)
| Comparison | Δ success |
|---|---|
| + checks | 0.0 pp [−2.5, +2.5] |
| + revision | −1.7 pp [−5.0, +1.7] |
| whole loop (B3 → B4) | −1.7 pp [−5.8, +1.7], +6% tokens |
- Answer-level revision turned **0** wrong answers into right ones.
- Answer checks flagged 26% of wrong answers — and 17% of right ones.

### Slide 11 — RQ3: why — one case (1:00)
**U13**: Welch t-test, working vs. non-working days; the data contains `cnt = 99999`.
1. Agent's audit step: finds `cnt_max = 99999`. ✔
2. Runs the t-test **with the outlier kept** → p = 0.73.
3. Python recomputation agrees → every check passes.
4. Correct (outlier excluded): p ≈ 0.00004 — **the opposite conclusion**.
Takeaway: the checks catch *inconsistent* computation; the dominant error is a *consistent* computation on
a wrong reading of the data. On rule-incomplete tasks B4 succeeded only 21%.
(Optional second case, false alarm: a right answer "1600" was rejected for quoting a number from the
check's own message — §8.3.)

### Slide 12 — Limitations and what we would do next (0:45)
- Checks do not test data-handling choices (which values were excluded, why) → next: checks on those choices.
- Number-grounding rule is too strict (rejects sums of results).
- Same model analyses and cross-checks; one model; 40 tasks.
- Next: hybrid policy (fixed workflow, dynamic on error), independent verifier, more models.

### Slide 13 — Conclusion (0:30)
- Tools: the biggest gain (8% → 58%).
- Dynamic selection: reaches capabilities a fixed workflow lacks (→ 83%), at 6× the cost.
- Executable checks: more **transparent** (every number has a source, every check a record), not more
  **accurate** — they verify consistency, not the reading of the data.
- Code, data, 720 run records and re-scoring script: all reproducible.

---

## Part 2. Demo script (about 2 minutes, during slide 4 or 5)

### Before the presentation (day before)

1. On the presenting laptop: `git pull`, then `setup.bat` once; the `.env` with the DeepSeek key must exist
   (**never commit it**; get the key from A privately, or present from A's laptop).
2. Rehearse both modes below at least once and time them.
3. Keep `results/formal-v2/success.png` and the replay mode ready in case the network fails.

### Mode 1 — Live run (preferred if the network is reliable)

1. Start: `run.bat` → backend http://localhost:8000, frontend http://localhost:5173.
2. In the UI choose **B4 · Proposed adaptive agent**.
3. Load the wine table with injected problems: `data/public/quality/wine_quality.csv`
   (**C: check in rehearsal how the UI selects or uploads a dataset and write the exact clicks here**).
4. Ask the U14 question:
   > This table combines Portuguese red and white Vinho Verde samples; wine_type identifies the original
   > table, quality is the sensory score, and alcohol is percent by volume. Report the Pearson correlation
   > coefficient between alcohol and quality across both wine types.
5. While it runs (in the formal run this task took ~22 s and ~31 k tokens), say: *"It first inspects the data, then chooses a tool for each step;
   every step is checked by code."*
6. Point at, in the step timeline: the chosen tool and its reason → a check outcome (often *unstable*
   because of duplicates, or a cross-check between Python and SQL) → the final answer with its source steps.
7. Acceptable answers: **r ≈ 0.469** (outlier and duplicates removed) or **0.444** (outlier removed,
   duplicates kept). If the agent answers **0.317**, it kept `alcohol = 100` — say so: *"this is exactly the
   failure our checks cannot see"*, and move on to slide 11.

### Mode 2 — Replay of saved runs (backup, no network or key needed)

Seven runs from the formal experiment are in `results/formal-v2/demo_runs/`:

| Run file | What it shows | Use on |
|---|---|---|
| `…-U14-full_system-645f80` | B4: duplicate check fires → cleans; SQL cross-check disagrees (329 vs 5,317 rows) → SQL fixed → agrees; right answer 0.469 | slide 5 |
| `…-U14-dynamic_no_verification-c329bf` | B3 on the same task: keeps the outlier, r = 0.317, wrong, nothing flags it | slide 5 / 11 |
| `…-U13-full_system-d9c215` | the slide-11 case: finds 99999, keeps it, p = 0.73, all checks pass | slide 11 |
| `…-U03-full_system-d3b8b8` | false alarm: right answer "1600" rejected for quoting 6498 and 1178, rewritten | Q&A |
| `…-U28-full_system-0b1ce1` / `…-2e958d` | same task twice: inspects first → 158% (right); skips inspection → 55% (wrong) | Q&A |
| `…-U26-dynamic_no_verification-506f89` | a chart task B2 cannot do: B3 builds a subscription-rate column and draws the bar chart by job | slide 9 |

To show them in the UI's run history, start the app with the replay folder (PowerShell, in the repo root):

```powershell
$env:RUNS_DIR = "results\formal-v2\demo_runs"
.\run.bat
```

Then open the history view and select the run. **Do not commit** new runs that a live demo adds to this
folder (`git status` before committing). C: confirm in rehearsal that the history view opens these runs.

---

## Part 3. Likely questions

| Question | Short answer |
|---|---|
| How is this different from a chatbot? | It acts in steps: chooses a tool, runs it, reads the result, checks it, decides the next step; all visible in the UI. |
| If checks did not help, why build them? | They make every number traceable and every failure recorded — that is how we could see *why* accuracy did not improve, and what kind of check would. |
| Why is dynamic selection so much more expensive? | Every step re-reads the full state and weighs all tools; more steps and longer prompts. |
| Are 40 tasks enough? | 3 repeats per task and task-level bootstrap CIs; large effects are significant, small ones we report as not detected. |
| Where does ground truth come from? | Computed by code, cross-checked by an independent script; never typed by hand. |
| Is it reproducible? | All 720 runs are stored; re-scoring all 738 answers reproduces every verdict. |
| Why not ask the LLM to verify itself? | Prior work finds intrinsic self-correction unreliable without external feedback; we let only code decide. |
