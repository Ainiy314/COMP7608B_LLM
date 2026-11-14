# Full paired evaluation: DeepSeek with/without Qwen review

Registered 2026-11-14, before full runs. Status: prepared; paid execution requires acceptance of the expanded estimate. The previous 16-run pilot is exploratory and excluded from this experiment's scores.

## Scope and identity

Use all 40 unchanged benchmark tasks and three repeats for each of full_system_v5 and full_system_v6_qwen: 240 new runs. Both use the current deepseek-flash analyst; the treatment adds the configured qwen-flash independent candidate reviewer via https://gemini-api.cn/v1 and curl transport. Use configs/experiment_qwen_reviewer.json. Preserve model IDs, code hashes, config, failures, raw trajectories, and reviewer usage. No official freeze-v6 tag has been created; identify this as the recorded experimental candidate.

This isolates adding this Qwen review workflow, not the effect of model diversity separately from the extra review role. It also does not isolate agent-chosen verification from forced verification: both arms retain the same existing B4 mechanisms.

## Outcomes fixed in advance

Primary: final-answer task_success_with_capabilities, paired over tasks. Average the three repeats within each task, bootstrap 40 paired task differences with 10000 samples and seed 0, report treatment-minus-control in percentage points and the 95% interval. Statistical evidence of improvement requires the interval's lower bound to exceed zero. Report the absolute effect even when not significant; do not stop early based on scores or add trials until significant.

Secondary: ordinary final-answer success, category and rule-type breakdowns, 32 non-chart tasks, repeat agreement, tool errors/crashes, latency, analyst/reviewer tokens and tokens per correct result, reviewer calls/choices and analyst adoption. These are descriptive, not independent confirmatory significance claims. All failures count under existing rules; no score-based reruns.

Review first-to-final changes manually when whole_answer fallback is used, multiple candidate values/labels are mentioned, or automatic analyst-choice matching is ambiguous. Preserve raw automatic labels and report audited transitions separately. In particular, do not repeat the pilot's U29 false first-answer correctness claim.

Chart scoring has known partial-coverage defects. Audit the actual plotted data and requested conclusion for the chart runs before treating an apparent gain as reliable. Report original automatic scores and any audit separately, with the same audit criteria for both arms. Do not alter historical benchmarks or primary automatic scores after inspecting outcomes. If complete plot-data evidence is missing, label the chart claim unresolved instead of declaring it correct.

The 40 tasks have already influenced development and the pilot; this is a paired benchmark rerun, not an unseen holdout evaluation. Three repeats and 40 task clusters may be insufficient to detect small effects. Failure to exclude zero does not establish equivalence. Accuracy gains, if any, must be interpreted jointly with latency, cost and miscorrections.

## Estimate, execution and storage

Pilot mean tokens: control24799.625, treatment28110.125. At120 runs/arm: about6.35M total tokens, including an estimated54k Qwen tokens if its pilot trigger frequency holds. Allow roughly8M total tokens for planning; this is not an enforced token or money cap. The pilot sample contains only rule-incomplete tasks, so actual all-task costs can differ substantially.

At the previously verified DeepSeek rates and pilot input/output mix, approximate DeepSeek cost is CNY11 off-peak to CNY22 peak before cache discounts; at8M tokens with similar mix, aboutCNY14–28. Qwen is billed by the relay: its displayed qwen0.8 does not establish currency, billing unit, or separate input/output rates, so no exact total-money promise is possible. Confirm the expanded token budget and acknowledge the unverified relay tariff before execution.

Run under outputs/eval/qwen_full_b_20261114/ in independent task shards if parallelism is used. Each shard gets its own records and runs directory; avoid threads because tools use process-global state. Use explicit task IDs and validate disjoint complete coverage of40 tasks×2 systems×3 repeats. Merge only this batch; do not import pilot or old-model runs. Back up each completed shard under backup/eval/qwen_full_b_20261114/. Never use outputs/runs/ for this experiment.

On repeated authentication, quota, connection, or reviewer failures, stop to diagnose rather than spend the whole batch on an unusable service. Resume completed records without rerunning failures. No real full-run requests have been sent at registration time.
