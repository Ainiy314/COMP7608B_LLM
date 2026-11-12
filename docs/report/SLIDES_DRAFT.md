# Presentation draft: slide outline, talk notes and (optional) demo script

**Draft by A, updated 2026-11-13 with the final (round-5) results, for C.** The format and length are not announced yet (TBA);
this draft assumes **about 10 minutes + Q&A** and 13 slides. Round-2 numbers come from
`results/formal-v2/results.md` and report chapter 8; round-4 numbers come from `results/formal-v4/results.md` and the round-4 formal
experiment (report chapter 7). Never mix the two. Slides in English; notes are short so that any of us can present.

Who presents what (suggestion): A — results and iteration story (8–11); B — benchmark and evaluation (6–7);
C — problem and system (1–5), conclusion (12–13). **The presentation is a slide talk; no live demo is planned.** Screenshots of
the web interface (taken from the replay runs below) stand in for a demo on slides 4–5 and 11.

---

## Part 1. Slide outline

### Slide 1 — Title (0:15)
**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification**
Group members, COMP7608B, date.

### Slide 2 — The problem (0:45)
- Analysts ask questions about tables in natural language: "Is rental demand different on working days?"
- One prompt cannot compute over 17,000 rows → plausible but invented numbers.
- A fixed workflow cannot adapt to dirty data or unexpected results.
- The answer may silently depend on a data-handling choice nobody examined (keep `cnt = 99999` or not).

*Notes:* DSBench: the best agent solves 34% of realistic tasks. Our question: which agent capabilities help,
and can the agent notice and correct its own data-handling mistakes?

### Slide 3 — Research questions (0:30)
| | Question |
|---|---|
| RQ1 | Does letting the agent choose its tools beat a fixed workflow? |
| RQ2 | Does agent-chosen verification with a pre-answer review let the agent correct its own errors? |
| RQ3 | What does verification catch and miss; can we flag the answers that need a human? |
| RQ4 | What does each capability cost? |

### Slide 4 — How the agent works (1:00)
Diagram (C's architecture figure, report §3.1):
`question → understand → [choose one action from the state → run → update state → guardrails] → answer → pre-answer review → answer + reliability flag`
- 6 tools: inspect · Python · SQL · statistics · charts · **verification**. The LLM (DeepSeek) **chooses** each step.
- Every system uses the same prompt; systems differ only in tools and control-flow switches.

### Slide 5 — Verification is a tool the agent chooses (1:00)
- **Sensitivity:** re-run an earlier step on the data without the flagged values → two results side by side,
  plus what was removed ("99999 is 102× the largest other value").
- **Range check:** count values outside a valid range (grades 0–20).
- **Recompute:** same quantity with another tool, compared number by number.
- **Pre-answer review:** if the answer used a column with an unexamined problem, the system computes the
  alternative result and the agent decides once more.
- Principle: code computes evidence; the agent decides; passing is not the same as being right.

### Slide 6 — Benchmark (0:45)
- 40 tasks, 5 categories × 8: exploration, aggregation, statistics, charts, multi-step.
- 10 adapted from DSBench; 30 on 4 public UCI tables (bike rentals, wine, student grades, bank marketing).
- 28 tasks with injected problems; 8 **rule-incomplete** tasks: the question does not say how to clean.
- Ground truth computed by code and cross-checked by an independent script.

### Slide 7 — Experimental design (0:45)
| System | Selection | Verification | Review |
|---|---|---|---|
| B1 | no tools (sees 20 rows) | – | – |
| B2 | fixed: inspect → Python | – | – |
| B3 | dynamic | – | – |
| B4 (ours) | dynamic | agent-chosen tool + guardrails | ✓ |
+ ablations: fixed + verification; B4 without review.
- 40 tasks × 3 repeats per system (480 new runs, 7.1 M tokens; B1, B2 reused); only the `FINAL_ANSWER:` line is scored; 95% CIs by resampling tasks.
- New metric: **first answer vs. final answer** — did the agent correct itself?

### Slide 8 — Main result (1:00)
Figure: `results/formal-v5/success.png`.
| System | Success |
|---|---|
| B1 no tools | 18% |
| B2 fixed | 58% |
| B3 dynamic | 83% |
| B4 (final, round 5) | 86% |

*Notes:* tools +40 pp; dynamic selection +24 pp (replicated); B3 → B4 +3.3 pp [+0.8, +6.7] — significant but small,
and mostly not from self-correction (slide 11).

### Slide 9 — RQ1: dynamic selection (0:45)  (round-2 numbers, unchanged design)
- B2 → B3: **+24 pp** [+10, +38]; without the 8 chart tasks **+8 pp** [−3, +21], not significant.
- After a tool error, switching tools succeeded 86% vs. 50% when retrying the same tool.
- Cost: ~6× tokens (3.4 k → 20.3 k per run).

### Slide 10 — How we got here: the first verification design failed (0:45)
- Round 2: code ran checks at fixed points. B3 → B4: −1.7 pp [−5.8, +1.7]; **every system's first answer was its final answer.**
- Why: checks tested whether computations *agree*; the errors were consistent computations on wrong data
  choices. And B3's prompt also asked for cross-checks, so B3 was not a no-verification baseline.
- Fix (round 4): verification as a tool the agent chooses; evidence about data choices; review before release.

### Slide 11 — RQ2/RQ3: the agent sees the evidence — and usually keeps its answer (1:00)
**U28 (test run):** answer 55% → review holds it → system re-runs without 99999 → agent: "a sentinel" →
recomputes → **158% (correct)**.
**U13 (formal run):** p jumps from 0.73 to 0.00004 without 99999; agent keeps 0.73 "as the task specifies".
- Round 4: review held 37/120 answers, **0 changed**; round 5 (display defect fixed): 35 held, **1 corrected**, 0 harmed.
- The agent verified on its own in 15/120 runs.
- Reliability flag: 64% of wrong answers flagged, 22% of right ones (B3's flag: 48% false alarms);
  unflagged answers 90% correct.
- Why: a display defect (fixed in round 5) and, mainly, the model's literal reading — removing the shared
  instruction "handle it the way the task specifies" did not change it.

### Slide 12 — Limitations and what we would do next (0:45)
- The model defends a literal reading even after naming a value impossible; a reviewer that is the same
  model shares this bias.
- Inspection knows statistics, not the domain (invalid but not extreme values).
- Few tasks need self-correction; one model; 40 tasks.
- Next: a different model as reviewer; data dictionaries for valid ranges; tasks with more correctable errors.

### Slide 13 — Conclusion (0:30)
- Tools are the biggest gain; dynamic selection reaches capabilities a fixed workflow lacks.
- Verification as the agent's own tool makes data choices visible and risky answers identifiable —
  but the agent rarely changes its answer: external evidence is necessary, not sufficient.
- Next: test the "as the task specifies" instruction; a different model as reviewer; data dictionaries.
- Everything is reproducible: code tags, run records, re-scoring scripts.

---

## Part 2. Demo script (optional — only if the announced format asks for a demo)

Not needed for a slide talk. The replay runs below are what the screenshots for the slides are taken from.

### Before the presentation (day before)

1. On the presenting laptop: `git pull`, then `setup.bat` once; the `.env` with the DeepSeek key must exist
   (**never commit it**; get the key from A privately, or present from A's laptop).
2. Rehearse both modes below and time them.

### Mode 1 — Live run (preferred if the network is reliable)

1. Start: `run.bat` → backend http://localhost:8000, frontend http://localhost:5173. The page offers the
   final systems (B1–B4); the default (last in the list) is **B4 · Proposed adaptive agent (round 5)**.
2. Load the bike table with injected problems: `data/public/quality/bike_sharing_hour.csv`
   (**C: write the exact clicks for selecting or uploading a dataset**).
3. Ask the U28 question (report Appendix A, U28).
4. While it runs, say: *"It chooses a tool for each step. Before it answers, the system checks which data
   problems the answer touched."*
5. Point at: a step marked **Run by the system** (the sensitivity replay, both results), the answer marked
   **Held for review**, the agent's next decision, and the final answer's **reliability flag**.
6. Acceptable answers: **158.2% / 158.3%** (the 99999 value excluded). If the agent answers **55%**, it kept
   the value: point at the flag ("Depends on a data-handling choice") and say this is the case slide 11 discusses.

### Mode 2 — Replay of saved runs (backup, no network or key needed)

Round-2 runs are in `results/formal-v2/demo_runs/` (the old design: no verification tool, no review):

| Run file | What it shows |
|---|---|
| `…-U13-full_system-d9c215` | round 2: finds 99999, keeps it, p = 0.73, every check passes |
| `…-U14-dynamic_no_verification-c329bf` | B3 keeps the outlier, r = 0.317, wrong, nothing flags it |
| `…-U26-dynamic_no_verification-506f89` | a chart task B2 cannot do |

Round-4 runs are in `results/formal-v4/demo_runs/`:

| Run file | What it shows |
|---|---|
| `…-U28-full_system_v4_auto-fa036c` | self-correction: held → system replay → "sentinel" → 158% (saved before two display fixes: the system step's title is lowercase and its objective shows the previous step's) |
| `…-U28-full_system_v4_auto-8efa42` | same task, the agent keeps 55%; flagged |
| `…-U13-full_system_v4_auto-db6dc9` | formal run: held, both p-values shown, kept 0.73 "as the task specifies"; flagged |
| `…-U13-dynamic_no_verification-41d320` | B3 on the same task: 0.73, no evidence |

```powershell
$env:RUNS_DIR = "results\formal-v4\demo_runs"   # round 2: results\formal-v2\demo_runs
.\run.bat
```

Then open the history view and select the run. Do not commit runs that a live demo adds to this folder.

---

## Part 3. Likely questions

| Question | Short answer |
|---|---|
| How is this different from a chatbot? | It acts in steps: chooses a tool, runs it, reads the result, decides the next step; all visible in the UI. |
| Isn't the review just prompt engineering? | The review is control flow: code holds the answer and computes the alternative result; the text the model reads states facts. Every dynamic system has the same prompt; the effect is measured by switching the review off. |
| Why did the first verification design fail? | It checked that computations agree; the errors were consistent computations on wrong data choices. It was also run by code, not chosen by the agent. |
| Is the reviewer multi-agent collaboration? | A second role with its own isolated context; with the same model it shared the analyst's bias and did not help. A different model is future work. |
| Why is dynamic selection more expensive? | Every step re-reads the state and weighs all tools; more steps and longer prompts. |
| Are 40 tasks enough? | 3 repeats per task and task-level bootstrap CIs; large effects are significant, small ones we report as not detected. |
| Where does ground truth come from? | Computed by code, cross-checked by an independent script; never typed by hand. |
| Why not ask the LLM to verify itself? | Without external feedback self-correction is unreliable; our verification gives executable evidence (two results, a range violation) and the agent decides. |
