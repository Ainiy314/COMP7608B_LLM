# 下次上手用的 prompt

把下面这段发给 Claude 即可。最后更新：2026-11-13。

---

继续 COMP7608B 的数据分析 agent 项目。先读 `HANDOFF_PROMPT.md` 的“当前状态”和 `docs/team/WEEK_PLAN.md` 第 5 节（三份分工的打勾清单），**不要通读其他文档**，用到再查。任务要求以 `docs/course/project_requirement.markdown` 为准。现在是第四轮：代码、试跑、网页、文档、第四轮正式实验都已完成，报告已写入结果；接下来是决定是否追加实验，以及 B、C 的工作。下一步见“接下来做什么”。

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

## 当前状态（2026-11-13，第四轮正式实验之后）

- **提交**：`main` 上的全部工作已提交，**尚未推送**（远端停在 `8ae352b`；用户说推送时再推，推 `main` 和标签）。标签 `freeze-v4` = 第四轮正式实验所用的 agent 代码（`ae62679`；实验在 `335785c` 上跑，两者只差报告文档）。
- **formal-v2（第二轮）**：`results/formal-v2/`，报告第 8 章。
- **第四轮正式实验**：`results/formal-v4/`（表、图、`demo_runs/` 4 个回放运行）；原始记录 `outputs/eval/formal-v4/`，已备份 `D:/COMP7608B_LLM/backup/eval/`。B3、B4（`full_system_v4_auto`）、B4 去掉自查（`full_system_v4_no_review`）、固定 + 验证各 120 次，713 万 token；B1、B2 沿用 formal-v2。
- **结果**：B4 81.7%、B3 82.5%（−0.8pp [−5.0, +3.3]）；动态选择 +24.2pp（重复了第二轮）；所有系统错 → 对、对 → 错都是 0；自查停下 37 次，没有改变任何答案；agent 主动验证 15/120 次；可靠性标记误报 48% → 22%、检出 64%。事先定的三条成功标准都没完全达到。
- **原因**（`docs/evaluation/ROUND4_RESULTS.md` 第 5 节）：29/37 次 agent 理解了证据仍坚持原样，理由是“as the task specifies”，呼应共用提示词里“handle it the way the task specifies”一句；7/37 次被一个缺陷误导（被停下的答案在状态里显示为“REJECTED（failed verification）”，`agent/state_view.py` 第 58 行附近）。
- **文档**：报告第 7 章、9.1、9.3、10、11 和幻灯片已写入结果；`ROUND4_RESULTS.md`（结果、诊断、下一步建议）；`HANDOFF_B.md`（第 10 节：结果对 B 的意义）、`HANDOFF_C.md`（第 6 节：结果、回放运行、截图）；WEEK_PLAN 已更新。
- **第五轮（`freeze-v5` = `69f149c`，实验已完成：`results/formal-v5/`、`docs/evaluation/ROUND5_RESULTS.md`）**：修复后的 B4 85.8%，B3 → B4 +3.3pp [+0.8, +6.7]（主要不来自自我纠正），正式实验里 1 次自我纠正；删掉指令没有改善。缺陷修复（`AnalysisState.rejected_answers`）；消融开关 `AgentConfig.data_handling_instruction`；`configs/experiment_v5.json`（网页默认读它）；事先登记 `docs/evaluation/ROUND5_PREREG.md`（跑完不改）。
- **成就汇总**：`docs/team/ACHIEVEMENTS.md`（交接给组员时用）。
- **B = Jinyan（用 Codex）**；C 未认领。多 agent（审查者）、范围提取留给 B / 未来工作。

## 接下来做什么

1. 【已完成】第五轮实验：按 `ROUND5_PREREG.md` 第 2 节跑 168 次（约 330 万 token），按第 3 节判定，结果写进新的 `docs/evaluation/ROUND5_RESULTS.md`、报告第 7 章；之前的说明（① 修复“被停下的答案显示为 rejected”的缺陷并重跑 B4（120 次，约 240 万 token）；② 对“按题目要求处理数据问题”这句共用指令做事先定好的消融，B3、B4 同样替换（规则不完整的 8 题 48 次约 90 万，或全部 240 次约 430 万）。做之前写定措辞和判定标准；改了行为就是新版本（`freeze-v5`），结果单独报告）。
2. 用户说推送时推送 `main` 和标签，然后通知 B、C（交接文档已写好）。
3. 报告 7.9 节案例分析正文（素材：`results/formal-v4/demo_runs/`）。
4. 处理 Jinyan 的考题复核（判定原则由全组决定，不因模型的答案而改）。
