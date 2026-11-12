# 下次上手用的 prompt

把下面这段发给 Claude 即可。最后更新：2026-11-12。

---

继续 COMP7608B 的数据分析 agent 项目。先读 `HANDOFF_PROMPT.md` 的“当前状态”和 `docs/team/WEEK_PLAN.md` 第 5 节（三份分工的打勾清单），**不要通读其他文档**，用到再查。任务要求以 `docs/course/project_requirement.markdown` 为准。代码和实验已经完成，现在是写报告、处理组员反馈、准备展示的阶段。下一步见“接下来做什么”。

---

## 工作规则

- 称呼用户“心爱的主人”，用中文回复；遵守 `workrule.txt`，结尾说明改了哪些文件、跑了什么测试、结果和遗留问题。
- 不调用真实模型，除非用户说开始；真实运行前先给 token 估算。实验用 `scripts/run_eval.py --out <目录>`，轨迹会存进该目录的 `runs/`，不会碰 `outputs/runs/`。
- 用户明确说了才 commit 和 push（2026-11-12 起用户会直接让 Claude push，没说就不推）。`.env` 不提交。`private/` 是给用户本人看的，已在 `.git/info/exclude` 里排除，不要提交。
- 任务只改 `scripts/build_benchmark_tasks.py`，不手改 JSON。**代码已冻结在 `freeze-v2`**：改变 agent 行为的修改算新版本，结果不能和正式实验混用。
- 报告里的每个数字要能在 `results/formal-v2/` 或运行记录里查到；没算过的说法不写。

## 环境的坑

- Python 用 `.venv/Scripts/python.exe`，系统的 `python` 是空壳，没有输出也不报错。
- 重新生成任务后，8 个 CSV 会变成 CRLF，内容没变。执行 `git checkout -- data/public/*.csv data/public/quality/*.csv` 还原，再跑 `--check`。
- 超长或多层 heredoc 会让 Bash 解析失败，长内容用 Write 写到 scratchpad 再运行。
- 打印运行记录里的文字要设 `PYTHONIOENCODING=utf-8`，否则遇到 `−` 等字符会报 gbk 编码错误。

## 当前状态（2026-11-12）

- **已推送（2026-11-12）：** `main` 到 `2af52f9`，以及标签 `freeze-v1`、`freeze-v2`，远端是 `github.com/Ainiy314/COMP7608B_LLM`。本地和远端一致。
- **文档（2026-11-12 整理）：** 所有文档都在 `docs/` 下（team、report、design、evaluation、course、archive），索引是 `docs/README.md`。根目录只留 `README.md`、`HANDOFF_PROMPT.md`、`workrule.txt`。两张结果图原来被 `.gitignore` 的 `*.png` 挡住了，现在已放行 `results/**/*.png`。
- **分工：** `docs/team/WEEK_PLAN.md`。B 是 Jinyan（用 Codex），交接说明 `docs/team/HANDOFF_B.md`。组员从第 0 节读起。A（用户本人）的部分已基本完成；B、C 等用户通知后开始。
- **代码：** 冻结在标签 `freeze-v2`（提交 `22d01d3`）。后端 534 条测试通过。之后的提交只加了脚本和文档，没有改 agent 行为。
- **正式实验：** 40 题 × 6 系统 × 3 次 = 720 次，8.49M token，1 次崩溃。原始记录在 `outputs/eval/formal-v2/all/`（不进 git，备份在 `D:/COMP7608B_LLM/backup/`），汇总、结果表和图在 `results/formal-v2/`。
- **主要结论：** 工具 +50pp；动态选工具 +24pp（去掉画图题 +8.3pp，不显著），token 约 6 倍；检查和修订对正确率没有可测量的影响（B3→B4 −1.7pp [−5.8, +1.7]），多 6% token；答案级修订 0 次把错改对；规则不完整的题所有系统都差。
- **展示：** `docs/report/SLIDES_DRAFT.md`（A 起草的 13 页大纲、演示脚本、问答），等 C 做成幻灯片。
- **报告：** `docs/report/REPORT_DRAFT.md`（英文），每一章都有初稿。第 7、8 章和 9.1 节是 A 的；第 2 章、9.2–9.5 节、第 10、11 章、附录 A 也由 A 起草，等 B、C 审阅。附录 A 由 `scripts/build_task_appendix.py --write` 生成。
- **脚本：** `report_results.py`（结果表和图）、`merge_eval.py`（合并并行的几部分）、`rescore_eval.py`（离线重新评分；用当前任务文件重评 738 个答案，结论全部一致）、`build_task_appendix.py`。
- **试跑和正式实验的记录：** `docs/evaluation/EVALUATION_WEAKNESSES.md` 第 8、9 节。
- **给用户的通俗总结：** `private/项目总结_给主人看.md`（不进 git）。

## 接下来做什么

1. 用户通知 B、C（话术在 `private/` 总结第 7 节）。报告和展示的模板、时长、截止日期都还没公布（TBA）；公布后先对照调整 `docs/report/REPORT_DRAFT.md` 和 `docs/report/SLIDES_DRAFT.md`。
2. **B 的考题复核清单（约定 11-13 晚交）：** 只修真正的错误（标准答案算错、合理的理解漏列），改 `scripts/build_benchmark_tasks.py`，重新生成，用 `scripts/rescore_eval.py outputs/eval/formal-v2/all --out outputs/eval/formal-v2/rescored` 重评，再跑 `report_results.py`；报告第 7 章和 9.4 节写明改了什么，原数字保留。
3. B 补全参考文献里标了 **[B: ...]** 的 3 条（TRAJECT-Bench、评测综述、llmbook），核实第 2 章的引用。
4. C：网页截图（3.5 节）、架构图（3.1 节）、同步 4 份过时文档、模板公布后转 LaTeX。幻灯片大纲和演示脚本 A 已起草（`docs/report/SLIDES_DRAFT.md`），C 做成幻灯片并彩排；回放用的 7 个运行在 `results/formal-v2/demo_runs/`（启动前设 `$env:RUNS_DIR = "results/formal-v2/demo_runs"`）。
5. 用户可能要的帮助：把 `docs/report/SLIDES_DRAFT.md` 按公布的时长调整；答辩问答（`docs/report/SLIDES_DRAFT.md` 第 3 部分、`private/` 总结第 9 节）。
6. 已知：U20 在全部 18 次运行里都错（动态系统都把折线画在原始行上，没先按小时求平均；折线图工具不做聚合），已写进报告 9.3 节。
