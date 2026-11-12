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

## 当前状态（2026-11-13，实验全部完成）

- **远端**：`main` 和标签 `freeze-v2`、`freeze-v4`、`freeze-v5` 已推送；最终代码 `freeze-v5`。
- **五轮迭代**：`docs/team/ITERATIONS.md`（每轮做了什么、结果、改进）；成就汇总 `docs/team/ACHIEVEMENTS.md`。
- **最终结果**（`results/formal-v5/`，报告第 7 章）：B1 18.3%、B2 58.3%、B3 82.5%、**B4 `full_system_v5` 85.8%**（B3 → B4 +3.3pp [+0.8, +6.7]，主要不来自自我纠正，只有 1 次改对）；用工具 +40pp、动态选工具 +24pp。删掉“按题目要求处理”这句共用指令没有改善（`docs/evaluation/ROUND5_RESULTS.md`）。
- **记录**：formal-v2、formal-v4、formal-v5 和各次试跑都在 `outputs/eval/`，已备份到 `D:/COMP7608B_LLM/backup/eval/`。
- **报告**：每一章都有内容；7.9 案例、7.10 第五轮已写；剩下的 TODO 只有 C 的架构图和截图。幻灯片大纲数字已更新。
- **交接**：`docs/team/HANDOFF_B.md`（Jinyan，用 Codex：考题复核、第 2 章、第 5、6 章审阅、可选优化及缺陷清单）、`docs/team/HANDOFF_C.md`（C 未认领：装好跑通、截图、架构图、审阅、幻灯片、排版）；WEEK_PLAN 已更新。

## 接下来做什么

1. 收到 Jinyan 的考题复核清单后：只修真正的错误，改 `scripts/build_benchmark_tasks.py`，用 `scripts/rescore_eval.py` 对 formal-v2、v4、v5 的记录离线重评，报告写明改了什么。判定原则如果由全组改变，所有系统按新原则重评，报告里两种判定都给出。
2. 如果 Jinyan 决定做优化（缺陷清单 `HANDOFF_B.md` 第 7 节，最值得试的是换模型当审查者）：先事先登记（参照 `ROUND5_PREREG.md`），改了行为打 `freeze-v6`，结果单独报告。
3. 课程公布报告模板和评估要求后：对照检查指标和篇幅，配合 C 排版。
