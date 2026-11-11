# 下次上手用的 prompt

把下面这段发给 Claude 即可。最后更新：2026-11-12。

---

继续 COMP7608B 的数据分析 agent 项目。先读 `HANDOFF_PROMPT.md` 的“当前状态”和 `EVALUATION_WEAKNESSES.md` 第 2 节，**不要通读其他文档**，用到再查。任务要求以 `project_requirement.markdown` 为准。下一步见“接下来做什么”第 1 条。

---

## 工作规则

- 称呼用户“心爱的主人”，用中文回复；遵守 `workrule.txt`，结尾说明改了哪些文件、跑了什么测试、结果和遗留问题。
- 不调用真实模型，除非用户说开始；费用已不是顾虑，但第一次真实运行前要先给 token 估算。真实运行设 `RUNS_DIR=outputs/trial_runs`，不要动 `outputs/runs/`。
- 用户明确说了才 commit，push 由用户做。`.env` 不提交。
- 任务只改 `scripts/build_benchmark_tasks.py`，不手改 JSON。

## 环境的坑

- Python 用 `.venv/Scripts/python.exe`，系统的 `python` 是空壳，没有输出也不报错。
- 重新生成任务后，8 个 CSV 会变成 CRLF，内容没变。执行 `git checkout -- data/public/*.csv data/public/quality/*.csv` 还原，再跑 `--check`。
- 超长或多层 heredoc 会让 Bash 解析失败，长内容用 Write 写到 scratchpad 再运行。

## 当前状态

- **排期和分工：** 见 `WEEK_PLAN.md`，目标 2026-11-15 全部完成。
- **已提交（未 push）：** `210db72` 任务修复（W3、W4、W13）；冻结版本见标签 `freeze-v1`。
- **2026-11-12 代码收尾：** 沙箱放开 `print`、`locals`、`import re`（旧运行里这三种报错分别是 71、45、48 次）；画图题自动评分（W10，答案类型 `chart`）；U27 改题；`run_eval.py` 加 `--out`、`--ids`、`--repeats`，运行轨迹默认存进实验目录自己的 `runs/`；新增 `scripts/merge_eval.py` 合并并行跑的几部分。后端 530 条通过。
- **并行跑法：** 每个进程跑一组系统、各用自己的 `--out`，跑完用 `merge_eval.py` 合并。不用线程（pyplot、stdout 截获、随机种子都是进程级的）。
- **试跑已完成（2026-11-12）：** 结论在 `EVALUATION_WEAKNESSES.md` 第 8 节。修了 3 个工具问题（柱状图和箱线图的轴、统计工具的分组标签、沙箱的 numpy 子模块），后端 534 条通过。不做 A5。
- **没有任何正式实验结果。** 10-06 和 10-11 的旧记录只能当调试参考。

## 接下来做什么

1. 提交并打标签 `freeze-v2`（等用户同意）。
2. 正式实验：40 题 × 6 系统 × 3 次，约 1000 万 token，3 个进程约 1 小时，要用户说开始。每个进程用 `--out outputs/eval/formal-v2/pN`，跑完 `merge_eval.py` 合并到 `formal-v2/all`，立刻备份。
3. 汇总脚本和结果图；报告第 7、8 章。
4. 组员 B、C 的工作见 `WEEK_PLAN.md` 第 5 节。
