# 下次上手用的 prompt

把下面这段发给 Claude 即可。最后更新：2026-11-13。

---

继续 COMP7608B 的数据分析 agent 项目。先读 `HANDOFF_PROMPT.md` 的“当前状态”和 `docs/team/WEEK_PLAN.md` 第 5 节（三份分工的打勾清单），**不要通读其他文档**，用到再查。任务要求以 `docs/course/project_requirement.markdown` 为准。现在是第四轮：代码、试跑、网页、文档已完成，等用户确认后提交、打标签、跑第四轮正式实验，再写结果。下一步见“接下来做什么”。

---

## 工作规则

- 称呼用户“心爱的主人”，用中文回复；遵守 `workrule.txt`，结尾说明改了哪些文件、跑了什么测试、结果和遗留问题。
- 不调用真实模型，除非用户说开始；真实运行前先给 token 估算。实验用 `scripts/run_eval.py --out <目录>`，轨迹会存进该目录的 `runs/`，不会碰 `outputs/runs/`。
- 用户明确说了才 commit 和 push（2026-11-12 起用户会直接让 Claude push，没说就不推）。`.env` 不提交。`private/` 是给用户本人看的，已在 `.git/info/exclude` 里排除，不要提交。
- 任务只改 `scripts/build_benchmark_tasks.py`，不手改 JSON。改变 agent 行为的修改算新版本：formal-v2 对应 `freeze-v2`，第四轮正式实验前打 `freeze-v4`；不同版本的结果不混用。
- **不靠提示工程**：机制必须在代码里（工具、状态、控制流），所有动态系统共用一段提示词，系统之间只用配置开关区分；任何改动都要能回答“删掉这句提示词，机制还在不在”。看到结果后不改措辞去凑结果。
- 报告里的每个数字要能在 `results/` 或运行记录里查到；没算过的说法不写；formal-v2 的数字只放报告第 8 章。

## 环境的坑

- Python 用 `.venv/Scripts/python.exe`，系统的 `python` 是空壳，没有输出也不报错。
- 重新生成任务后，8 个 CSV 会变成 CRLF，内容没变。执行 `git checkout -- data/public/*.csv data/public/quality/*.csv` 还原，再跑 `--check`。
- 超长或多层 heredoc 会让 Bash 解析失败，长内容用 Write 写到 scratchpad 再运行。
- 打印运行记录里的文字要设 `PYTHONIOENCODING=utf-8`，否则遇到 `−` 等字符会报 gbk 编码错误。

## 当前状态（2026-11-13）

- **提交**：第三、四轮的全部工作已提交并打标签 `freeze-v4`（2026-11-13），**尚未推送**；远端停在 `8ae352b`。
- **formal-v2（第二轮，`freeze-v2`）**：720 次运行，结果在 `results/formal-v2/`。工具 +40pp，动态选择 +24pp；检查和修订没有作用；所有系统首答即终答。
- **复核**（`docs/evaluation/REQUIREMENT_AUDIT.md`）：验证由代码自动跑、不是 agent 选的（违背 proposal）；B3 的提示词也要求交叉检查（B3 在 80/120 次运行里交叉检查）；检查查的是前后一致，查不出数据处理选择。诊断见 `docs/evaluation/CHECKS_DIAGNOSIS.md`。
- **第三轮**（A7，驳回没说明处理方式的答案）：57 次试跑，无效，`configs/experiment_v3.json`。
- **第四轮（当前代码，`configs/experiment_v4.json`）**：`tools/verification.py`（agent 选的验证工具：sensitivity、range_check、recompute）；护栏（`agent/verifier.py`）；答案检查只记录不驳回；发布前自查（`agent/core.py` 的 `_hold_for_review`）；A：敏感性结果附被去掉的值的事实；C：自查时系统做敏感性（`review_auto_sensitivity`）；B：独立审查者 `agent/reviewer.py`（同模型，没帮上忙）；可靠性标记 `agent/coverage.py`；迭代指标 `scripts/iteration_metrics.py`。
- **试跑**（`docs/evaluation/ROUND4_TRIALS.md`，记录在 `outputs/eval/v4-smoke*`，未备份）：12 题 × 1 次 × 5 个版本；第一次出现首答错 → 终答对（U28、U14）；模型和同模型审查者常坚持“题目没要求就不改数据”。**B4 已定 = A + C（`full_system_v4_auto`）**；多 agent（审查者）不进正式实验，留给 Jinyan。
- **网页**：已适配（验证工具、“Run by the system”、“Held for review”、可靠性标记、审查意见），默认读 `experiment_v4.json`（`EXPERIMENT_CONFIG` 可改）。测试：后端 577 条、前端 92 条通过；前端 `npm run build` 通过。
- **文档**：全部改成第四轮口径；旧设计文档在 `docs/archive/`；报告第 1、3、4、6 章已按第四轮重写，第 7 章等结果，第 8 章是迭代历史（formal-v2 的数字都在这里）。
- **B = Jinyan（用 Codex）**，交接 `docs/team/HANDOFF_B.md`；C 未认领。

## 接下来做什么

1. 用户说推送时再推送（`main` 和标签 `freeze-v4`）。
2. 用户同意后跑第四轮正式实验：B3、B4、B4 去掉自查（`full_system_v4_no_review`，只差自查）、固定 + 验证，共 480 次，约 690 万 token（`configs/experiment_v4.json` 的 `_formal_systems`）。B3 必须重跑。跑前先给 token 估算；用 `scripts/run_eval.py --config configs/experiment_v4.json --out outputs/eval/<名字>`，可按系统分进程并行，再用 `scripts/merge_eval.py` 合并。
3. 跑完：`scripts/report_results.py`、`scripts/iteration_metrics.py` 出结果；报告第 7 章、9.1、11 填数字；幻灯片 8、11、13；挑 3–4 个运行做演示回放。
4. 处理 Jinyan 的考题复核（尤其是 8 道规则不完整题的判定原则），只修真正的错误。
5. 备份 `outputs/eval/v3-trial-a7`、`v4-smoke*` 和正式实验记录到 `D:/COMP7608B_LLM/backup/`。
