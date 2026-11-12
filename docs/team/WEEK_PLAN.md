# 最后一周的计划和分工

读者：全组。建立：2026-11-11，更新：2026-11-12。目标：**2026-11-15（周日）全部内容完成**，11-16 留作缓冲。
本文取代 `docs/archive/00-WORKDISTRIBUTION_DRAFT.md` 的排期部分；那份文件里的研究问题和背景仍然有效。

---

## 0. 组员从这里开始

**现在的状态（2026-11-12）：** 代码已冻结（标签 `freeze-v2`），正式实验已经跑完（720 次运行），
报告初稿 `docs/report/REPORT_DRAFT.md` 除第 2 章外都有内容。剩下的工作是：**审阅和完善报告、写第 2 章、做幻灯片和演示、同步文档**。

**按这个顺序读，每份只读标出的部分：**

| 顺序 | 文件 | 读什么 | 用时 |
|---|---|---|---|
| 1 | `docs/team/WEEK_PLAN.md`（本文） | 第 1–3 节（项目是什么、怎么衡量、做到什么算完），再看第 5 节里**自己那一份** | 10 分钟 |
| 2 | `docs/report/REPORT_DRAFT.md` | 全文通读一遍：这就是我们要交的报告 | 30 分钟 |
| 3 | `results/formal-v2/results.md` | 全部实验数字；图在同一目录 | 10 分钟 |
| 4 | 自己那一份列出的素材 | 只在写到对应章节时查 | 按需 |

**不用读：** `HANDOFF_PROMPT.md`（给 Claude 的交接）、`linshi.txt`、`docs/archive/Check_challenges.txt`、`docs/archive/00-WORKDISTRIBUTION_DRAFT.md`（已被本文取代）。
`docs/course/project_requirement.markdown` 是课程要求，有疑问时以它为准；`docs/course/proposal.markdown` 是我们交过的提案。

**怎么拿到最新内容：** `git pull`（A 推送之后）。改报告直接改 `docs/report/REPORT_DRAFT.md`，提交前先 `git pull`，避免冲突；
各人只改自己负责的章节，改别人章节的意见写在群里。

---

## 1. 这个项目是什么（一页回顾）

**用户问题。** 分析师用自然语言问一张表格的问题（“去掉重复和异常值后，两组的平均值差多少，显著吗？”）。
大模型直接回答会编数字；固定流程的 agent 遇到脏数据或意外结果不会变通；而且两者都不会发现自己算错了。

**我们做的系统。** 一个数据分析 agent，每一轮：

1. 看当前分析状态（数据现在长什么样、前面做了什么、哪些失败了）；
2. **自己选**下一步用哪个工具：`data_inspection`、`python_analysis`、`sql_analysis`、`statistical_analysis`、`visualization`；
3. 执行，把结果写回状态；
4. **代码检查**这一步（执行状态、数值范围、独立重算、可疑输出、去重敏感性、跨工具交叉检查、方法前提）；
5. 提交答案时再检查答案（答案溯源、数字溯源、分析声明是否和实际做的一致）；
6. 检查不通过就**修订**（换参数、换工具、回到前面），有次数上限。

后端 FastAPI，前端 Vue 网页可以选系统、看每一步和检查结论、回看历史运行。

**研究问题（报告围绕它写）。**

| 编号 | 问题 | 用哪组比较回答 |
|---|---|---|
| RQ1 | 动态选工具比固定顺序好吗 | B2 对 B3 |
| RQ2 | 检查和修订有没有把答案改对 | B3 对 B4；“检查但不修订”的消融格 |
| RQ3 | 检查发现了什么、漏了什么、误报了什么 | 警报指标、失败案例、规则不完整的题 |
| RQ4 | 这些能力的代价 | token、调用数、步数、延迟、每个正确答案的成本 |

**六个系统（同一套代码，开关不同）。** B1 不用工具；B2 固定顺序（先看数据再算）；B3 动态选工具、无检查；B4 完整系统；
另加两个消融格：固定 + 检查、动态 + 检查但不修订。

## 2. 怎么衡量

40 道题（10 道改编自 DSBench，30 道基于 4 个 UCI 公开数据集；5 类各 8 题；28 道注入了数据问题；8 道规则不完整）。
6 个系统 × 40 题 × 3 次 = 720 次运行。分数按题先平均，再按题 bootstrap 求 95% 区间。

| 课程要求 | 我们的指标 |
|---|---|
| Task quality | 成功率（只判 `FINAL_ANSWER` 行）、结果准确度、计入必需能力的成功率 |
| Reliability | 检查结论分布、检出率和误报率、修订后改对的比例（recovery） |
| Latency / Cost | 平均延迟、步数、工具调用数、模型调用数、token、每个正确答案的 token |
| Robustness | 有数据问题和没有数据问题的题的成功率之差；3 次重复结论一致的比例 |
| 工具选择 | 必需能力覆盖率；遇到挫折后换没换工具、换了之后成功没有 |

立场：比较对象是基线，不是人；检查通过不等于答案正确，分开报告；没有差异也如实写。

## 3. 做到什么程度算做完

**必须有（缺一项就不算完成）：**

- [ ] 代码冻结在一个标签上，别人照 `README.md` 能装好并跑通一道题（网页和命令行都行）
- [ ] 正式实验跑完：6 系统 × 40 题 × 3 次，记录已备份
- [ ] 结果表：每个系统的上面 5 类指标，带 95% 区间；第 4 节的 5 项成对比较
- [ ] 报告：按 `docs/report/REPORT_DRAFT.md` 的章节写完，每个 RQ 有数字和至少一个具体案例；局限和与 proposal 的出入单独成节
- [ ] 展示：幻灯片、现场演示一道题，并备好已保存的运行（网络出问题时回看）
- [ ] 文档与代码一致：`docs/design/ARCHITECTURE.md`、`docs/team/INTRODUCTION.md`、`docs/design/WORKFLOW_DESCRIPTION.md`、`docs/design/VERIFICATION_REGISTRY.md` 没有过时的描述

**应该有（时间紧就砍，砍了写进局限）：**

- ~~画图题的自动评分（W10）~~ 已完成（2026-11-12）
- A5：提交答案时才做的去重敏感性检查（W11），否则 B4 的误报率和成本偏高，写成已知局限
- 已知对错的中间结果集（W2），离线量每条步骤检查的检出率和误报率

**明确不做（写进未来工作）：** A6 假设检验、A7 发现覆盖、R1 语义审查、配对的干净版和注入版任务、网页再打磨。

## 4. 排期

| 日期 | 阶段 | 完成标志 | 状态 |
|---|---|---|---|
| 11-12 周四 | 阶段 1：代码收尾并冻结；试跑 | 标签 `freeze-v1`；试跑 10 题 × 6 系统 × 1 次，写一页结论 | 已完成；试跑后修复为 `freeze-v2` |
| 11-13 周五 | 阶段 2：正式实验 | 40 题 × 6 系统 × 3 次跑完、合并、备份 | |
| 11-14 周六 | 阶段 3：结果表和案例；报告各章初稿 | 结果表、图、置信区间；全部章节有内容 | |
| 11-15 周日 | 阶段 4：定稿、幻灯片、彩排 | 报告和幻灯片定稿 | |
| 11-16 周一 | 缓冲 | | |

冻结以后，任何改变 agent 行为的修改都算新版本，结果不和旧版本混在一起。只修崩溃，不调行为。
如果试跑决定要做 A5，它算 `freeze-v2`，正式实验用 v2。

**报告是必交的。** 课程要求里 Report & Code 合占 50%，展示占 30%；报告模板和要求还没公布（TBA）。
先按 `docs/archive/REPORT_OUTLINE.md` 写，模板公布后再对照调整。正文用英文。

## 5. 三份工作

三个人并行，各自打勾。每个人的部分都能独立开工，只有一处依赖：C 写 Results 和 Case Studies 要等 A 的结果，所以 A 自己写这两章。
人员：**A = 负责实验的人（用 Claude 跑）**，B、C 由另外两位组员认领，认领后把名字写在标题后面。

### A：实验和结果（负责人：____）

- [x] 代码冻结：画图题自动评分、沙箱、并行跑实验，标签 `freeze-v1`
- [x] 试跑（11-12）：结论见 `docs/evaluation/EVALUATION_WEAKNESSES.md` 第 8 节；修了 3 个工具问题（`freeze-v2`）；不做 A5
- [x] 正式实验（提前到 11-12 完成）：720 次运行，8.49M token，备份在 `D:/COMP7608B_LLM/backup/`
- [x] 汇总脚本 `scripts/report_results.py`；结果在 `results/formal-v2/results.md`
- [x] 结果图：`results/formal-v2/success.png`、`cost_vs_success.png`
- [x] 报告第 7 章 Results、第 8 章 Case Studies（初稿已写进 `docs/report/REPORT_DRAFT.md`）
- [x] 9.1 回答研究问题（初稿已写进 `docs/report/REPORT_DRAFT.md`）
- [x] 结果已放进仓库：`results/formal-v2/`
- [x] 报告 9.2–9.5、第 10、11 章初稿，附录 A（生成）
- [x] 离线重新评分脚本 `scripts/rescore_eval.py`：用当前任务文件重评 738 个答案，结论全部一致（可复现）
- [ ] 按 B 的复核清单改任务（只修真正的错误），用 `rescore_eval.py --out` 重评；报告写明改了什么，保留原数字
- [ ] 推送到远端，通知 B、C 开始

**交付：** `outputs/eval/<正式实验>/summary.json`、结果表和图、报告 7、8、9.1。

### B：基准、评测方法和相关工作（负责人：Jinyan）

**交接说明：`docs/team/HANDOFF_B.md`（先读这份）。** 素材：`docs/evaluation/EVALUATION_WEAKNESSES.md`（第 1–6、8、9 节）、`docs/course/proposal.markdown`（参考文献）、`data/benchmark_tasks.json`、`docs/course/project_requirement.markdown`。

- [ ] **复核任务**（正式实验已经跑完，复核只影响评分，不用重跑；改动由 A 在生成脚本里做并离线重新评分，**不要手改 JSON**）：
  - 8 道规则不完整的题的可接受答案（`docs/evaluation/EVALUATION_WEAKNESSES.md` 第 3 节 W3 的表），“什么算合理的理解”站不站得住
  - 9 道题的 SQL 标注（W13）；抽查 10 道题的 `valid_tools` 和 `required_capabilities`
  - 8 道画图题的评分规则（报告附录 A 里 U20–U27 的 Answer 列）
  - 意见写成清单交给 A，**11-13 晚上前**
- [ ] **第 2 章 Related Work：A 已写初稿（2.1 数据分析 agent 和基准、2.2 工具使用和轨迹评测、2.3 验证和自我修正）。B 要做：逐条对照原文核实引用的说法；用 proposal 的 `references.bib` 补全 TRAJECT-Bench、评测综述、llmbook 三条；转成 BibTeX**
- [ ] 审阅并完善第 5 章 Benchmark、第 6 章 Evaluation Method（A 已写初稿）
- [ ] 审阅 9.4 Threats to Validity、9.5 与 proposal 的出入（A 已写初稿）
- [x] 附录 A 任务列表：已由 `scripts/build_task_appendix.py` 生成，任务有改动时重新运行 `--write`
- [ ] 全文核对：报告里提到的数字和 `results/formal-v2/results.md` 一致

**交付：** 复核清单（11-13 晚）；第 2 章和参考文献；第 5、6 章、9.4、9.5 的修改稿。

### C：系统章节、文档、可运行性和展示（负责人：____）

素材：`docs/design/ARCHITECTURE.md`、`docs/design/RELIABILITY.md`、`docs/design/VERIFICATION_REGISTRY.md`、`docs/design/WORKFLOW_DESCRIPTION.md`、`README.md`。

- [ ] 在另一台电脑上按 `README.md` 从头安装，跑通网页和一道题；把卡住的地方改进 README
- [ ] 截图：网页运行一道题的界面，放进第 3.5 节
- [ ] 画系统架构图，替换第 3.1 节的文字图
- [ ] 审阅并完善第 1 章 Introduction、第 3 章 System Design、第 4 章 Verification（A 已写初稿；第 4 章两张检查表要对照 `docs/design/VERIFICATION_REGISTRY.md` 核实每一条的描述）
- [ ] 审阅 9.2、9.3、第 10、11 章（A 已写初稿）
- [ ] 同步 4 份过时的文档：`docs/design/ARCHITECTURE.md`、`docs/team/INTRODUCTION.md`、`docs/design/WORKFLOW_DESCRIPTION.md`、`docs/design/VERIFICATION_REGISTRY.md`。以代码、`docs/evaluation/EVALUATION_WEAKNESSES.md` 和报告为准；主要过时的是评分方式、重复次数、置信区间、画图题评分、沙箱规则、测试数量（现在后端 534 条）
- [ ] 幻灯片：**A 已写草稿 `docs/report/SLIDES_DRAFT.md`**（13 页大纲、每页讲稿要点、时间分配、谁讲哪页的建议、答辩问答）。C 要做：做成真正的幻灯片，加架构图和两张结果图，按公布的时长调整
- [ ] 演示：**A 已写演示脚本（`docs/report/SLIDES_DRAFT.md` 第 2 部分）**，备用回放的 7 个运行在 `results/formal-v2/demo_runs/`。C 要做：彩排两种模式（现场跑 U14；断网时回放），把网页里选数据集的具体点击步骤补进脚本，确认历史页能打开回放运行
- [ ] 报告模板公布后：把 `docs/report/REPORT_DRAFT.md` 转成模板格式（LaTeX），统一格式和引用；附录 B 写个人贡献

**交付：** 截图和架构图；第 1、3、4 章和 9.2、9.3、10、11 的修改稿；同步后的 4 份文档；幻灯片和演示；排版后的报告。

## 6. 规则

- 不手改任务 JSON，只改 `scripts/build_benchmark_tasks.py`。
- 真实模型运行要先估算 token 并得到同意；记录写到 `outputs/trial_runs` 或 `outputs/eval/`，不动 `outputs/runs/`。
- `.env` 不提交。每批实验跑完立刻备份 `outputs/`。
