# 文档目录（2026-11-13，最终版）

组员先读 `team/ITERATIONS.md`、`team/ACHIEVEMENTS.md`，再读 `team/WEEK_PLAN.md` 和自己的交接说明（`team/HANDOFF_B.md` 或 `team/HANDOFF_C.md`）。
实验结果（表格、图、演示回放）在仓库根目录的 `results/`，不在这里。

| 目录 | 内容 | 谁用 |
|---|---|---|
| `team/` | `WEEK_PLAN.md`：分工、进度和打勾清单；`INTRODUCTION.md`：项目上手；`HANDOFF_B.md`、`HANDOFF_C.md`：给 B（Jinyan）、C 的交接说明；`ITERATIONS.md`：五轮迭代各做了什么、结果、改进（刚加入先读）；`ACHIEVEMENTS.md`：我们取得了什么（附证据） | 全组 |
| `report/` | `REPORT_DRAFT.md`：最终报告初稿（英文）；`SLIDES_DRAFT.md`：幻灯片大纲、演示脚本、答辩问答 | 全组 |
| `design/` | 当前系统的设计：`ARCHITECTURE.md`（系统、循环、工具、系统配置、实验设计决定、仍存在的问题）、`RELIABILITY.md`（验证工具、护栏、发布前自查、审查者、可靠性标记） | C（第 3、4 章素材）、想读代码的人 |
| `evaluation/` | `REQUIREMENT_AUDIT.md`：对照课程要求和 proposal 的复核、第四轮的改法、七种能力的对应、会不会落入“不够格”的类型；`CHECKS_DIAGNOSIS.md`：第一到三轮的检查为什么没用；`ROUND4_TRIALS.md`：第四轮的小规模试跑；`ROUND4_RESULTS.md`：第四轮正式实验的结果、诊断和下一步；`ROUND5_PREREG.md`、`ROUND5_RESULTS.md`：第五轮（缺陷修复、指令消融）的事先登记和结果；`EVALUATION_WEAKNESSES.md`：评测设计的问题清单和 formal-v2 的记录 | B（第 5、6 章、9.4）、A |
| `course/` | `project_requirement.markdown`：课程要求（以此为准）；`proposal.markdown`：开题报告和参考文献 | 全组 |
| `archive/` | 已被取代的旧文档，只留作历史记录，内容和当前代码不一致 | 一般不用看 |

## 口径

- **当前系统 = 第五轮的 B4**（`full_system_v5`，`configs/experiment_v5.json`，标签 `freeze-v5`；网页默认读它）：验证是 agent 选择的工具，代码只做护栏和发布前把关。第四轮的结果在 `results/formal-v4/`，第五轮在 `results/formal-v5/`。
- **formal-v2 = 第二轮的正式实验**（`configs/experiment.json`，代码标签 `freeze-v2`，结果在 `results/formal-v2/`）：验证由代码在固定时机自动运行。它的数字只出现在报告第 8 章“迭代历史”，不和第四轮的数字混用。
- 报告里的每个数字都要能在结果文件或运行记录里查到；报告附录 A 由 `scripts/build_task_appendix.py --write` 生成，不要手改。

## `archive/` 里的文件

| 文件 | 被谁取代 |
|---|---|
| `ARCHITECTURE_2026-10.md`、`WORKFLOW_DESCRIPTION_iteration1.md` | `design/ARCHITECTURE.md` |
| `RELIABILITY_rounds1-3.md`、`VERIFICATION_REGISTRY_rounds1-3.md` | `design/RELIABILITY.md`（代码注释里“RELIABILITY.md 第 N 节”多指这份旧版） |
| `INTRODUCTION_2026-10.md` | `team/INTRODUCTION.md` |
| `DECISIONS_2026-10.md` | `design/ARCHITECTURE.md` 第 8 节 |
| `00-WORKDISTRIBUTION_DRAFT.md` | `team/WEEK_PLAN.md` |
| `REPORT_OUTLINE.md` | `report/REPORT_DRAFT.md` |
| `Check_challenges.txt`、`explain.md` | 早期讨论笔记 |
