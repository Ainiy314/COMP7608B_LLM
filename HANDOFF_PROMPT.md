# 下次上手用的 prompt

把下面这段发给 Claude 即可。最后更新：2026-11-06。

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

- **已提交（未 push）：** `26868e8` 阶段 3，`86ca42b` 共享 DSBench 原始数据，`770276c` 评测框架第 3 版。
- **未提交：** 任务修复（W3、W4、W13），等用户说提交。
- **系统：** Agent 循环、5 个工具、检查阶段 0–3、6 个系统配置、网页都已完成。网页不再打磨。
- **评测框架第 3 版已完成：** `FINAL_ANSWER` 行评分、`categorical`、`alternatives`、`accept_below`、`required_capabilities`、策略事件、按题 bootstrap、成对比较、鲁棒性、`repeats=3`、`--resume`。新文件是 `evaluation/tool_evidence.py`、`evaluation/uncertainty.py`、`tests/test_evaluation_framework.py`。
- **任务修复已完成：** 3 道泄露题改了题干；9 题标了 SQL；U03、U10、U11、U13、U14、U16、U28、U29 改成规则不完整。可接受答案和 SQL 标注**等一位组员复核**。
- **验证：** 后端 516 条通过；假模型 720 次运行 0 崩溃。前端 86 条未重跑，前端代码没变。
- **没有任何正式实验结果。** 10-06 和 10-11 的旧记录只能当调试参考，Jinyan 的 output 不需要。
- 提示词新增了 `FINAL_ANSWER` 行，所有系统都受影响；旧文档里“系统提示词 3,035 字符”已过时。

## 接下来做什么

1. **画图题（W10）：** 代码检查图表类型、变量、坐标轴，加人工评分的录入入口。
2. **A5（W11）：** 用户尚未最终确认“只做 A5，不做 A6、A7、R1”。开始前确认。
3. **已知对错的中间结果（W2）：** 离线，不花 token。
4. **组员复核：** W3 的可接受答案、W13 的 SQL 标注。
5. **报告大纲：** 草稿在 `REPORT_OUTLINE.md`，等用户确认。
6. **其余待确认：** 放开 Python 沙箱的 `print`、`import re`；保留 D06–D08；步数用完的答案不检查，写进报告；不做重复调用护栏和提示词精简；全程用 `deepseek-chat`；报告和展示的截止日期。
7. 同步过时文档，打标签冻结版本，用户同意后先小规模试跑（约 150 万 token），再正式实验（约 1400 万 token）。
