# 下次上手用的 prompt

> **2026-11-14 B 的最新续接入口：`docs/team/HANDOFF_B_NEXT_SESSION.md`。** 用户已要求当前停下。B的复核、后续DeepSeek＋Qwen实验及一致性门控均有新记录；下面2026-11-13内容保留为历史正式v5交接，不代表后续可选实验尚未进行。不要自动继续付费运行；新实验未证明显著提升，也未替换freeze-v5正式结果。

把下面这段发给 Claude 即可。最后更新：2026-11-13。

---

继续 COMP7608B 的数据分析 agent 项目。先读 `HANDOFF_PROMPT.md` 的“当前状态”和“接下来做什么”，再读 `docs/team/ITERATIONS.md`（五轮迭代各做了什么、结果、为什么改）和 `docs/team/WEEK_PLAN.md` 第 5 节（三人的任务清单），**不要通读其他文档**，用到再查（目录在 `docs/README.md`）。任务要求以 `docs/course/project_requirement.markdown` 为准。现在系统和实验都已完成（最终代码 `freeze-v5`），处于报告和展示阶段：A 等 B 的考题复核、配合可能的优化，B、C 按交接说明工作。下一步见“接下来做什么”。

---

## 工作规则

- 称呼用户“心爱的主人”，用中文回复；遵守 `workrule.txt`，结尾说明改了哪些文件、跑了什么测试、结果和遗留问题。
- 不调用真实模型，除非用户说开始；真实运行前先给 token 估算。实验用 `scripts/run_eval.py --config <配置> --out <目录>`，轨迹存进该目录的 `runs/`，不碰 `outputs/runs/`。每批跑完立刻备份到 `D:/COMP7608B_LLM/backup/eval/`。
- 用户明确说了才 commit 和 push（用户会直接说“提交”“推送”）。`.env` 不提交。`private/` 是给用户本人看的，已在 `.git/info/exclude` 里排除，不要提交。
- 任务只改 `scripts/build_benchmark_tasks.py`，不手改 JSON。**改变 agent 行为的修改算新版本**，打新标签（已有 `freeze-v2`、`freeze-v4`、`freeze-v5`，下一个是 `freeze-v6`）；不同版本的结果不混用。只改显示或文档不算行为改动。
- **追加实验先登记再跑**：改什么、跑哪些系统和题、怎么判定，写成文档（参照 `docs/evaluation/ROUND5_PREREG.md`），跑完不改判定标准；结果另写一份（参照 `ROUND5_RESULTS.md`）。
- **不靠提示工程**：机制必须在代码里（工具、状态、控制流），所有动态系统共用一段提示词，系统之间只用配置开关区分；任何改动都要能回答“删掉这句提示词，机制还在不在”。看到结果后不改措辞去凑结果。用户非常在意这一点。
- 报告里的每个数字要能在 `results/` 或运行记录里查到；没算过的说法不写；不夸大（例如 B4 比 B3 高 3.3pp，但主要不来自自我纠正，报告里就这样写）。formal-v2 的数字只放报告第 8 章。
- 改完文档后扫一遍有没有过时说法（`grep` “当前”“待跑”“待补” 等），检查报告交叉引用（`§x.y` 都有对应标题）和附录 A 是否同步（`scripts/build_task_appendix.py`）。

## 环境的坑

- Python 用 `.venv/Scripts/python.exe`，系统的 `python` 是空壳，没有输出也不报错。
- 打印运行记录里的文字要设 `PYTHONIOENCODING=utf-8`，否则遇到 `−` 等字符会报 gbk 编码错误。
- 重新生成任务后，8 个 CSV 会变成 CRLF，内容没变。执行 `git checkout -- data/public/*.csv data/public/quality/*.csv` 还原，再跑 `--check`。
- 超长或多层 heredoc 会让 Bash 解析失败，长内容用 Write 写到 scratchpad 再运行。
- 在 heredoc 里写 Python 改文件时，字符串里的 `\f`、`\d`、`\n` 会被转义：用原始字符串 `r"..."`，或者直接用 Edit 工具。sed 用 `#` 作分隔符时，内容里不能有 `#`（报告标题里有）。
- 用 `str.replace` 改文档前先 `assert t.count(old) == 1`，否则匹配不上会悄悄什么都不改。按 `---` 定位章节结尾时要小心，表格分隔行 `|---|` 也会匹配。
- 后台启动多个实验进程：每个进程用独立的命令行（`cd 仓库; nohup ... &`），不要把 `cd`、变量和第一个 `&` 写在同一串 `&&` 里，否则后面的进程拿不到。用 Monitor 盯进度（30 分钟会过期，要重新挂）；要停止时用 PowerShell 按命令行里的 `run_eval.py` 找进程结束。
- 后端用 `uvicorn backend.api.main:app --port 8000` 启动时没有 `--reload`，改了后端代码要重启才生效。网页默认读 `configs/experiment_v5.json`（`EXPERIMENT_CONFIG` 可改）。
- 浏览器检查：Claude in Chrome 的工具在这台机器上不可用。用 scratchpad 里单独的虚拟环境装 Playwright（不动项目的 `.venv`），驱动本机的 Edge（`channel="msedge"`，headless），脚本见上次会话的做法：选系统、上传 CSV、提交、展开步骤、截图。
- 前端的测试数据（`frontend/src/__fixtures__/`）在接口改动后要重新生成：`EXPERIMENT_CONFIG=configs/experiment.json .venv/Scripts/python.exe -m tests.support.frontend_fixture`。

## 当前状态（2026-11-13，实验全部完成）

- **远端**：`main`（`1357228`）和标签 `freeze-v2`、`freeze-v4`、`freeze-v5` 都已推送，本地和远端一致。最终代码 `freeze-v5`。测试：后端 583 条、前端 94 条。
- **五轮迭代**：`docs/team/ITERATIONS.md`（每轮做了什么、结果、改进）；成就汇总 `docs/team/ACHIEVEMENTS.md`。简述：第 1 轮搭系统；第 2 轮基准和 formal-v2（工具 +40pp、动态 +24pp、检查无作用）；第 3 轮 A7 试跑（无效）；第 4 轮全面复核、验证改为 agent 选择的工具 + 发布前自查、formal-v4；第 5 轮修复显示缺陷 + 指令消融、formal-v5。
- **最终系统** B4 = `full_system_v5`（`configs/experiment_v5.json`）：6 个工具（含 agent 选择的 `verification`）、护栏、发布前自查（系统做敏感性检查，结果会变就停一次）、可靠性标记。
- **最终结果**（`results/formal-v5/results.md`，报告第 7 章）：B1 18.3%、B2 58.3%、B3 82.5%、**B4 85.8%**（B3 → B4 +3.3pp [+0.8, +6.7]，显著，但多对的 4 次里只有 1 次是自查后的改正）；风险标记误报 22–23%，没被标出的答案 90–93% 正确。删掉“按题目要求处理数据问题”这句共用指令没有改善（`docs/evaluation/ROUND5_RESULTS.md`）：瓶颈是模型自身“照原样计算”的倾向。
- **记录**：formal-v2、formal-v4、formal-v5 和各次试跑都在 `outputs/eval/`（不进 git），已备份到 `D:/COMP7608B_LLM/backup/eval/`。回放运行在 `results/formal-v4/demo_runs/`（4 个）和 `results/formal-v2/demo_runs/`。
- **报告** `docs/report/REPORT_DRAFT.md`：每一章都有内容；第 7 章结果（7.9 案例、7.10 第五轮）、第 8 章迭代历史、9.1 已写；剩下的 TODO 只有 C 的架构图（3.1）和截图（3.5）。幻灯片大纲 `docs/report/SLIDES_DRAFT.md` 的数字已按最终结果更新。
- **交接**（都已推送）：`docs/team/HANDOFF_B.md`（Jinyan，用 Codex：考题复核、第 2 章、第 5、6 章审阅、全文数字核对、可选优化及缺陷清单）、`docs/team/HANDOFF_C.md`（C 未认领：装好跑通、截图、架构图、审阅、PPT 和演讲、排版）；两份开头都有任务表。`docs/team/WEEK_PLAN.md` 是全组入口。
- **展示**：按 PPT 演讲准备，不做现场演示（用户 2026-11-13 定；课程没要求部署和演示）。系统是只在本机运行的网站，没有部署到网上。
- **还没公布**：课程的报告模板、篇幅、截止日期、展示形式，以及“详细的评估要求”。

## 接下来做什么

1. **收到 Jinyan 的考题复核清单**（`docs/evaluation/TASK_REVIEW_B.md`）后：只修真正的错误，改 `scripts/build_benchmark_tasks.py` 重新生成，用 `scripts/rescore_eval.py <记录目录> --out <新目录>` 对 formal-v2、v4、v5 的记录离线重评，再跑 `scripts/report_results.py`；报告第 7 章、9.4 写明改了什么、原来的数字保留。判定原则如果由全组改变（例如认为“照原样计算”也可接受），所有系统按新原则重评，报告里两种判定都给出。
2. **如果 Jinyan 决定做优化**（缺陷清单在 `HANDOFF_B.md` 第 7 节，最值得试的是换一个模型当独立审查者，`agent/core.py` 的 `_run_candidate_review` 要能传入另一个 LLM）：先事先登记，改了行为打 `freeze-v6`，跑前给 token 估算，结果单独报告并更新 `ITERATIONS.md`。
3. **课程公布报告模板和评估要求后**：对照检查指标和篇幅（现在的草稿很长，可能要大幅压缩），配合 C 排版成 LaTeX。
4. 回答 B、C 的问题；最后统一检查报告的数字（`results/` 下的 `results.md` 和 `docs/evaluation/ROUND*_RESULTS.md`）。
