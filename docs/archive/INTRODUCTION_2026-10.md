  # 项目介绍(给队友的快速上手指南)

**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification**
COMP7608B 大语言模型课程项目。截至 2026-10-06。

我们的研究核心：

面向表格数据的多步分析任务，研究动态工具选择、可执行的结果验证和验证驱动的修订，
能否以及以多大代价提高答案的正确性和鲁棒性，并让系统能够指出哪些结果不可靠。


-----
一些须知：

运行结果储存在outputs/runs/目录下，在页面可以点击查看
画图任务的 PNG 存在 outputs/plots/，记录里只有路径
B1,B2,B3,B4是指baseline（页面上的system选择，如B1为LLM without tools, 我们的研究系统是B4），用于消融实验。

-----

这份文档回答四个问题:项目结构是什么、每个文件做什么(按一次分析的调用顺序讲)、agent 怎么选工具、
五个工具各做什么。最后有一张"想改什么 → 去哪个文件"的速查表。英文技术参考见 `docs/design/ARCHITECTURE.md`。

五个工具分别负责什么？

| 工具 | 负责什么 | 主要参数 | 局限 |
|---|---|---|---|
| `data_inspection` | 数据体检:结构、缺失值、重复行、描述统计、数据质量报告(缺失、文本型数字、离群值等)。只报告,不修改数据。 | `aspect`(overview / schema / missing / duplicates / describe / quality)、可选 `columns` | 只看不改,清洗要靠别的工具 |
| `python_analysis` | 通用计算沙箱:执行 pandas/numpy 代码,结果赋给 `result`。过滤、清洗、分组、聚合、算指标都靠它。清洗后的数据框会传给之后所有工具。 | `code` | 最通用,也最容易"包办一切",所以选择信号弱 |
| `sql_analysis` | 对工作数据框跑一条只读 SQL(表名 `data`):聚合、分组、过滤、排名。也是独立于 Python 的第二条计算路径,用来交叉检查结果。 | `query`、可选 `check_of` | 单表、内存 SQLite;没有统计函数(算不了 t 检验、p 值);文本型数字要 `CAST`,且 `CAST('unknown' AS REAL)` 会悄悄变成 0 |
| `statistical_analysis` | 统计检验:Welch t 检验、Pearson 相关、卡方检验、均值置信区间。读的是工作数据框(包括 Python 清洗后的结果)。 | `test`、`columns`、`group_by`、`confidence` | 只有这四种检验;没有回归、ANOVA、非参数检验 |
| `visualization` | 出图:直方图、柱状图、散点图、折线图、箱线图。输出 PNG,并返回图上的数值摘要,让模型"看到"图。 | `kind`、`x`、`y`、`group_by` | 只能看图,不能直接给出统计结论 |

---

## 1. 项目做什么

一个 LLM(DeepSeek)分析表格数据,**每一步自己决定用哪个工具**。每一步之后:

1. 工具真实执行,返回结果(observation);
2. 结果写进 `AnalysisState`(agent 的工作记忆);
3. **验证器**用可执行的方法检查结果(重算、范围检查、去重敏感性……,不是问 LLM "对不对");
4. 验证失败 → **修订**:失败原因进入下一次决策,模型据此换工具或改参数;
5. 通过 → 继续下一步或给出最终答案(最终答案也要验证)。

研究问题:**动态选工具 + 结果验证 + 自适应修订,能否提高 LLM 数据分析 agent 的准确性、鲁棒性和效率?**
所以系统必须能做对照:固定 vs 动态选工具、有无验证、有无修订(见第 8 节)。

设计原则(以 `docs/course/project_requirement.markdown` 和 `docs/course/proposal.markdown` 为准):工具是五个语义工具(proposal 列出的五类:数据检查、Python 计算、SQL 查询、统计分析、可视化);
代码里不能写死"检查→计算→统计→画图"的顺序;选哪个工具由 LLM 决定,代码只做校验;不能写针对某个具体任务的逻辑;API key 只走环境变量。

一定不要做

1. 不要让 LLM 判断自己的结果对不对，并把它当作验证。
2. 不要写针对具体任务的逻辑。agent 和验证器不能接触标准答案，检查也不能按我们注入的缺陷量身定做。
3. 不要在评测任务上调提示词和检查。dirty_sales.csv 只用于开发，正式评测用没见过的数据集。
4. 不要人为制造修订（比如强制每个任务修订一次）来“展示”闭环。
5. 不要把基线做弱。四个系统用同一个模型、同样的步数上限、同样的提示词骨架。
6. 不要用单次运行下结论。每个设置至少重复 3 次，并报告波动。
7. 不要只报告正确率。成本指标和失败案例都要报告，这是课程明确要求的。
8. 不要在日志里没有验证驱动修订的情况下，声称验证提高了准确性。
9. 不要在 B3、B4 里写死工具顺序。
10. 不要继续加工具或大功能（SQLite 文件、多表、多 agent）。范围已经够了。
11. 不要破坏可运行性：安装脚本、README、.env 流程保持可用，不提交密钥。
12. 不要省略局限性和设计权衡的讨论，它是评分项。

## 2. 整体架构

```
浏览器 (frontend/)          只负责展示后端返回的内容,不含任何推理
   |  HTTP  POST /api/analyze
FastAPI 后端 (backend/api/)   很薄:读数据集、创建 Agent、运行、整理响应
   |
Agent (agent/)              任务理解 → 循环{ 选工具 → 执行 → 更新状态 → 验证 → (修订) } → 最终答案检查
   |
工具 (tools/)               data_inspection | python_analysis | sql_analysis | statistical_analysis | visualization
                            五个工具读写同一个"工作数据框":python 清洗后的结果,后面的工具都能读到
```

两个容易混淆的概念:

- **`AnalysisState`(分析状态)= agent 的"工作记忆"**:每次决策都是**从它出发**做的。DeepSeek 自己在两次调用之间
  什么都不记得,后端每步把 state 渲染成文字塞进提示词。
- **Step 轨迹(trajectory)= 执行记录**:agent **做过什么**,按顺序。它是运行结束后从 state 已有的记录和事件里
  **推导**出来的(`agent/trajectory.py`),自己不存状态。页面上"Agent Trajectory"是它,"Analysis State"面板是前者。

---

## 3. 文件结构(按一次分析的调用顺序)

一次 `POST /api/analyze` 依次经过下面这些文件。

### 3.0 入口与配置

| 文件 | 做什么 |
|---|---|
| `.env` / `.env.example` | 环境变量:`LLM_PROVIDER`(deepseek/demo/mock)、`DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL` 等。现在用的是 HKU 提供的 DeepSeek 兼容接口(改 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL` 即可)。**不要提交 `.env`,也不要把真实 key 写进 `.env.example`。** |
| `backend/api/main.py` | FastAPI 应用。`GET /api/health`、`GET /api/systems`(界面可选的四个系统)、`POST /api/analyze`、静态目录 `/artifacts`(图片)。启动时读取 `.env`。 |
| `backend/api/schemas.py` | 请求/响应的 Pydantic 模型(`AnalyzeRequest`、`AnalyzeResponse`、`SystemsResponse`、`TrajectoryStepOut`、`AnalysisStateOut`……)。**改 API 字段先改这里。** |
| `backend/api/service.py` | `run_analysis`:按请求里的 `system`(默认 `full_system`)从 `configs/experiment.json` 找到系统定义 → 读数据集(`sample` 或上传的 `csv_text`)→ `evaluation.runner.build_system` 构造系统(和实验 runner 用同一个函数)→ `system.run` → 组装响应(旧字段 + `system` + `trajectory` + `analysis_state` + `answer` + `cost`)。`list_systems` 提供界面下拉框的内容。 |

### 3.1 LLM 接口

| 文件 | 做什么 |
|---|---|
| `agent/llm.py` | `LLMInterface`(`complete`、`complete_json`、`usage`);`DeepSeekLLM`(OpenAI 兼容接口,temperature=0);`MockLLM`(测试用);`build_llm_from_env()` 按 `LLM_PROVIDER` 选择。换模型提供方只改这里。 |
| `agent/demo_llm.py` | `LLM_PROVIDER=demo`:用固定规则代替 DeepSeek,只为了在没有 API 时试用界面。**不是评测用的,可以忽略。** |

### 3.2 Agent 主循环

| 文件 | 做什么 |
|---|---|
| `agent/core.py` | **`Agent` + `AgentConfig`,整个流程的指挥官**。只负责"编排",不含选择/执行/验证的具体逻辑。开关都在 `AgentConfig`:`max_steps`(8)、`max_revisions`(2)、`tool_selection_mode`(dynamic/fixed)、`verification_enabled`、`revision_enabled`、`task_understanding_enabled`、`disabled_verification_checks`、`fixed_tool_sequence`。 |
| `agent/events.py` | 内部事件类型(`TASK_STARTED … FINAL_RESULT`)和 `AgentEvent`。每个事件记录它发生在第几步。 |

### 3.3 任务理解

| 文件 | 做什么 |
|---|---|
| `agent/understanding.py` | `TaskUnderstander`:调一次 LLM,把任务改写成"目标 + 期望输出 + 可能需要的操作(只是提示,不是计划)+ 歧义点"。输出不可用时明确降级为原始任务并在日志里标出。 |

### 3.4 选工具(**核心**,详见第 5 节)

| 文件 | 做什么 |
|---|---|
| `agent/state_view.py` | 把 `AnalysisState` 渲染成提示词里的"当前状态"文字:原始任务、目标、子任务、数据质量发现、已完成动作(含**工具真实返回的结果**)、失败的尝试、验证状态。 |
| `agent/selector.py` | `ToolSelector`:拼提示词 → 调 LLM → 解析 → 校验。`FixedSequenceSelector` 是"固定顺序"基线。 |

### 3.5 执行工具与观察

| 文件 | 做什么 |
|---|---|
| `agent/executor.py` | `ToolExecutor`:**唯一真正调用工具的地方**。检查参数 → 执行 → 计时 → 生成给 LLM 看的紧凑结果 `view` → 写入 state。工具抛异常也会被接住并变成明确的错误结果。如果工具返回了新的数据框(`ToolResult.dataframe`),执行器把它设为工作数据框。 |
| `tools/base.py` | 工具的基类 `Tool`、`ToolSpec`(静态说明和先验)、`ToolResult`(含可选的 `dataframe`:工具替换工作数据框时填它),以及 `format_number`、`truncate` 等小工具函数。 |
| `tools/registry.py` | `ToolRegistry`:名字 → 工具,并把工具说明卡提供给选择器。**注册五个工具。** |
| `tools/data_inspection.py` `python_analysis.py` `sql_analysis.py` `statistical_analysis.py` `visualization.py` | 五个工具的实现,见第 6 节。每个工具还实现 `describe_result()`:决定 LLM 能看到结果的哪些部分。 |

### 3.6 更新分析状态

| 文件 | 做什么 |
|---|---|
| `agent/state.py` | **`AnalysisState` 及其记录类型**:`CompletedAction`(做过的动作和结果)、`DataQualityFinding`(数据质量发现)、`Observation`、`VerificationResult`、`RevisionRecord`、`AnswerAttempt`(每一次候选答案)。只做记录,不调 LLM。`MAX_OBSERVATION_DATA_CHARS = 800`(每个结果给 LLM 看多少字符)也在这里。`set_working_dataframe` 替换工作数据框,并把每次变化(哪一步、哪个工具、前后行列数、代码)记进 `working_frame_changes`。 |
| `agent/state_update.py` | "观察 → 状态更新":从 `data_inspection` 的结构化输出里提取数据质量发现(缺失、重复、文本型数字、离群值、负值);验证因数据问题失败时也记为发现。 |

### 3.7 验证

| 文件 | 做什么 |
|---|---|
| `agent/verifier.py` | `Verifier`。**步骤验证**:执行状态、数值范围、独立重算(仅 Pearson 和均值 CI)、可疑输出(None/NaN/空)、**去重敏感性**(在去重后的数据上重跑代码,结果变了记为"不稳定",不是失败)、**交叉检查** `CrossCheckStrategy`(调用带 `check_of` 时,和那一步的标量结果比较,见第 7 节)。**最终答案验证**入口 `verify_final`。 |
| `agent/answer_checks.py` | 最终答案检查:①**答案支撑**:必须有成功的工具分析;②**答案溯源**:模型声明的来源步骤必须真的返回了答案里的数字,来源链上不能有未解决的问题;③**数字溯源**:答案里的每个数字必须是某个步骤返回的(允许四舍五入),代码里的常量不算。 |
| `agent/provenance.py` | 答案溯源的具体逻辑:核对模型声明的来源步骤、建立来源链、没有声明时推断候选步骤。把"模型声明的""系统核实的""系统推断的"三种来源分开。 |
| `agent/numbers.py` | 从自由文本中提取和比较数字(支持逗号、百分号、k/万、科学计数法)。数字溯源和评测打分都用它。 |

### 3.8 修订

| 文件 | 做什么 |
|---|---|
| `agent/revision.py` | `Reviser`:限制修订次数(工具报错和检查结论两个额度,各 2 次)并给出策略标签(如"用清洗后的数据重算";交叉检查不一致时是 `resolve_cross_tool_disagreement`)。**它不选下一个工具**,修订后控制权回到选择器,失败原因已经在状态里了。 |

### 3.9 最终答案与轨迹

| 文件 | 做什么 |
|---|---|
| `agent/core.py` 的 `_handle_final_answer` | 模型给出最终答案 → 验证 → 通过则返回;失败则记为"被驳回"并回到选工具。步数用完时给一个"尽力而为"的未验证答案。 |
| `agent/trajectory.py` | 把 state + 事件聚合成用户能理解的 **Step** 列表(每步含:选择与候选评估、参数、观察、状态更新、验证、修订),并导出 `AnalysisState` 快照。 |

### 3.10 前端(按数据流)

| 文件 | 做什么 |
|---|---|
| `frontend/src/api.js` | 调后端:`analyze`、`getHealth`、`artifactUrl`。 |
| `frontend/src/App.vue` | 页面:输入任务、选数据集、"Start Analysis";结果区依次是 Task 卡片、时间线、Answer 卡片、Analysis State 面板。 |
| `frontend/src/components/StepTimeline.vue` | 步骤时间线,管理哪些卡片展开(默认全折叠,可"全部展开")。 |
| `frontend/src/components/StepCard.vue` | 单个步骤的卡片:折叠时显示摘要,展开后显示决策理由、**候选工具评估表**、参数、观察、模型的解读、状态更新、验证、修订、图片。只显示后端真的给了的数据。 |
| `frontend/src/components/AnalysisStatePanel.vue` | 独立的、可折叠的"工作记忆"面板。 |
| `frontend/src/format.js` | 显示用的辅助函数(工具名、图标、状态)。 |
| `frontend/src/*.test.js`、`components/*.test.js` | 前端测试(vitest)。测试数据在 `src/__fixtures__/`,由**真实后端**生成。 |

### 3.11 评测、基线、数据、脚本

| 文件 | 做什么 |
|---|---|
| `evaluation/tasks.py` | 评测任务格式(数据集 + 问题 + 标准答案 + 元数据)和加载器。 |
| `evaluation/scoring.py` | 按标准答案给答案打分(数值容差 / 关键词 / 需人工)。 |
| `evaluation/metrics.py` | 6 个指标:成功率、结果准确度、恢复率、验证有效性(检出率和误报率)、工具选择恰当性、效率。 |
| `evaluation/runner.py` | 读 `configs/experiment.json`,对每个系统 × 每个任务 × 每次重复运行并记录。`build_system` 按系统定义构造一个可运行的系统,界面和实验都用它。 |
| `baselines/no_tools.py` | 基线 1:LLM 不用任何工具直接回答。基线 2、3 只是 `AgentConfig` 的不同配置。 |
| `configs/experiment.json` | 实验定义:6 个系统(四个基线 + 2×2 消融的另外两格)、`ui_systems`(界面下拉框显示哪四个)、固定工具顺序、种子、重复次数、步数上限。 |
| `outputs/dev_runs/` | 早期手动保存的 12 次真实模型运行(JSON,格式不统一),调试时对照用,不是实验结果。 |
| `evaluation/run_store.py` | **运行记录**:每次运行(界面和评测)自动存到 `outputs/runs/<run_id>.json`,并在 `index.jsonl` 里加一行摘要。摘要写明:工具序列、每一步哪条检查没通过、每次修订的触发原因(工具报错 / 结果被检查否决 / 答案被驳回)、修订后 agent 做了什么(同一工具换参数 / 换工具)、答案是否通过验证;题目和 `data/tasks.json` 里某个任务完全相同时,还会按标准答案判对错。`GET /api/runs` 列出摘要,`GET /api/runs/{run_id}` 取回一次运行;页面底部的 "Run History"(`frontend/src/components/RunHistory.vue`)显示它们,点开后用同一个时间线回看。 |
| `data/sample.csv` | 内置的 12 行样例(city, department, sales, satisfaction)。 |
| `data/sales.csv` | 早期的小样例(目前代码未使用)。 |
| `data/tasks.json` | 19 个评测任务,**由脚本生成,不要手改**。 |
| `scripts/build_tasks.py` | 生成 `data/tasks.json`;标准答案用代码从 CSV 算出。 |
| `scripts/generate_dirty_dataset.py` | 确定性地生成带缺陷的 `data/dirty_sales.csv`(重复行、文本型 sales、离群值、缺失、无效值)。 |
| `scripts/run_eval.py` | 运行评测的命令行入口(**还没有正式运行过**)。 |
| `scripts/setup.ps1` `run.ps1` `test.ps1`、`setup.bat` `run.bat` | 安装、启动、测试的脚本。 |

> `data/dirty_sales.csv` 已经在仓库里(进入 git)。它是 dev 数据集:调提示词、工具和验证时用它。
> 如需重新生成:`python scripts/generate_dirty_dataset.py`。多个测试、`data/tasks.json` 和前端夹具依赖它。

### 3.12 测试与文档

- `tests/`:后端测试(`pytest`,315 项;前端 `vitest` 74 项)。`tests/support/reactive_llm.py` 是"只根据提示词决策"的测试替身,
  `tests/support/frontend_fixture.py` 生成前端夹具。不需要真实 API key。
  最近新增:`test_sql_analysis.py`(SQL 工具)、`test_cross_check.py`(交叉检查)、`test_working_dataframe.py`(工作数据框)、
  `test_systems.py`(四个基线和 `/api/systems`)。
- `docs/course/proposal.markdown`、`docs/course/project_requirement.markdown`(课程要求)、
  `docs/design/DECISIONS.md`(实验设计问题 D1–D9,D1 已决定)、`README.md`(安装使用)、`docs/design/ARCHITECTURE.md`(英文技术参考)、
  `workrule.txt`(AI 协作时的工作效率规则)、`docs/archive/explain.md`、`linshi.txt`(团队笔记,非系统代码)。

---

## 4. 一次运行的完整流程

```
POST /api/analyze
 └ service.run_analysis
    └ Agent.run
       ├ 创建 AnalysisState
       ├ 任务理解 (LLM 调用 1 次)
       ├ 循环 (最多 max_steps 次)
       │   ├ ToolSelector.select      ← 状态渲染成提示词 → DeepSeek → 校验
       │   ├ 吸收决策:模型对上一步结果的"解读"、子任务、模型自己报告的发现
       │   ├ 决策是 "final_answer"?
       │   │    是 → 最终答案检查 → 通过或未能检查:返回 / 失败或不稳定:记为被驳回,回到循环开头
       │   ├ ToolExecutor 执行工具 → Observation
       │   ├ 状态更新 (新的数据质量发现)
       │   ├ Verifier 检查这一步,得到五种结论之一
       │   ├ 失败 → 撤销这一步对工作数据框的改动
       │   └ 失败或不稳定 → Reviser 记录修订 → 回到循环开头(原因已在状态里)
       └ 步数用完 → 尽力而为的答案,标为"未检查"
    └ 组装响应:trajectory + analysis_state + answer + cost
浏览器渲染:时间线(每步可展开)+ Analysis State 面板
```

---

## 5. Agent 选择工具的逻辑(重点)

**核心原则:LLM 决定,代码只校验。** 代码里没有任何"给工具打分再选最高"的逻辑。

**输入(每一步都重新构造)**:

- 五个工具的**说明卡**:名称、描述、能力、参数格式、必填参数,以及静态的**先验**(`prior_expected_reliability`、
  `prior_estimated_cost`,是我们手写的固定数值,只是给模型参考);
- **当前分析状态**:原始任务、当前目标、当前子任务、已建立的数据质量发现、**每个已完成动作**(参数、状态、
  验证结果、**工具真实返回的结果**、模型自己的解读)、失败或被驳回的尝试、验证状态、被驳回的最终答案。

**模型必须输出(JSON)**:

1. `interpretation`:上一步结果说明了什么;
2. `next_objective`:下一步要达成什么;
3. `candidates`:**对五个工具逐一评估**——相关度、可靠性、成本(都是 0–1)和理由;
4. `selected_tool` + `arguments`(或 `final_answer`)、`confidence`、`reason`。

**代码校验(`agent/selector.py::_parse_and_validate`)**:

- 工具必须存在;必填参数必须齐全;
- **完全相同且已失败的调用不能原样重复**(除非之后有过成功的动作——数据可能变了);
- 分数限制在 [0,1];未知工具的候选被丢弃;
- 违反时把错误告诉模型重问,最多 2 次,仍失败则**明确地**退回 `data_inspection`(理由里写 `guardrail fallback`)。
- 注意:**成功的重复调用目前不会被拦截**(见第 11 节)。

**提示词里关于交叉检查的一句话**:要独立检查一个重要的标量结果时,用另一个工具(例如 `sql_analysis`)重算同一个量,
并传 `check_of`=那个结果的步骤编号。要不要检查、用哪个工具,仍然由模型决定。

**为什么这样设计**:研究要检验的是"模型根据状态和观察做选择"是否有价值。如果用固定的成本/可靠性公式决定工具,
就变成了启发式规则,而不是动态选择。候选评估被完整记录下来(还附上先验),之后可以分析模型的判断和先验是否一致。

**"动态"体现在哪里**:同一个任务,不同数据和不同中间结果会产生不同轨迹。简单任务可以是"检查 → 答案",
复杂任务可以是"检查 → Python → 统计 → 可视化 → 答案"。失败后模型会读到真实的报错或验证失败原因并调整。
测试 `tests/test_dynamic_selection_tasks.py` 证明了:工具结果进入下一次决策、报错后工具选择改变、验证失败触发修订。

**基线对照**:`FixedSequenceSelector` 按预设顺序调用工具(顺序为 `data_inspection → python_analysis`,见 `docs/design/DECISIONS.md` D1 和第 8 节),
LLM 只负责填参数,这样和动态版本的差别只在"选哪个工具"。

---

## 6. 五个工具分别做什么

所有工具都读取同一个工作数据框(`state.dataframe`),返回 `ToolResult`,并且不会因为预期错误崩溃(错误会作为明确的失败结果返回)。

### ① `data_inspection` — 摸清数据现在是什么状态

- 用途:先了解数据再动手;检查数据质量假设。**只报告,不清洗。**
- 参数:`aspect`(`overview` / `schema` / `missing` / `duplicates` / `describe` / `quality`),可选 `columns`。
- 质量报告会指出:缺失值、**整行重复**、文本列里混着非数字(`non_numeric_text`,如 sales 里的 `unknown`)、
  离群值(超出 3 倍 IQR)、负值。
- 注意:指定 `columns` 时,重复行只在这些列上比较,会被标成 `duplicates_in_columns`("不是整行重复")。
- 图片/大表不会进入提示词,只给紧凑摘要。

### ② `python_analysis` — 处理数据并完成一般计算

- 用途:清洗(去重、转类型、过滤)、分组、聚合、比例、变化率等。
- 参数:`code`——一段 pandas/numpy 代码,答案必须赋给变量 `result`。`df`、`pd`、`np`、`scipy`、`stats` 已预置。
- 限制(沙箱):**没有 `print`**(真实运行中模型踩过这个坑)、只能导入 numpy/pandas/scipy/math/statistics/itertools/collections。
- **清洗结果会传给后续步骤**:如果代码把 `df` 重新赋值(如 `df = df.dropna()`),这个新数据框就成为**工作数据框**,之后所有工具(统计、可视化、检查)都读它。代码在工作数据框的**副本**上运行;运行结束后,只要 `df` 的内容和运行前不同(包括原地修改、只改已有列的值、转换类型),就会被记录并成为新的工作数据框。原始数据保存在 `AnalysisState.initial_dataframe` 里,不会被改动。每次变化都会写入日志,并显示在给模型的状态里。
- 返回:标量原样给出;Series/dict 给前 20 项;DataFrame 只给形状、列名和前 5 行。

### ③ `statistical_analysis` — 判断差异/关系是否有统计意义

- 用途:Welch t 检验(`ttest_ind`)、Pearson 相关(`pearsonr`)、卡方检验(`chi2_contingency`)、均值置信区间(`describe_ci`)。
- 参数:`test`、`columns`,可选 `group_by`、`groups`、`confidence`。
- 它读的是**工作数据框**。如果列还是文本(比如脏数据的 `sales` 没清洗)会直接报错;先用 `python_analysis` 清洗
  (把 `df` 重新赋值),它就能读到清洗后的数据。以前它只能读原始数据,模型常常绕过它、直接在 `python_analysis`
  里用 scipy 做检验;这个问题已经修好。
- 局限:只有这四种检验。回归、方差分析(ANOVA)、非参数检验、时间序列都没有。要补的话,在这个工具里加 `test` 的取值,不再加新工具。

### ④ `visualization` — 用图形帮助理解分布、趋势、关系

- 用途:直方图、柱状图、散点图、折线图、箱线图。
- 参数:`kind`、`x`,可选 `y`、`group_by`。
- 图保存到 `outputs/plots`,页面通过 `/artifacts/...` 显示。
- 因为 LLM 看不到图片,工具**同时返回图背后的数字**:直方图的分箱计数、箱线图的中位数/四分位/离群点、散点图的相关系数、折线图的端点。

### ⑤ `sql_analysis` — 用 SQL 做聚合、分组、排序,并作为独立的计算路径

- 用途:求和、计数、均值、分组、排名。它和 `python_analysis` 是**两条独立的计算路径**,用来互相检查结果(见第 7 节"交叉检查")。
- 参数:`query`(一条只读的 `SELECT`,或 `WITH ... SELECT`),可选 `check_of`(要复算的那个结果的步骤编号)。
- 工作方式:每次调用把当前工作数据框**复制**进内存里的 SQLite,表名固定为 `data`。只允许一条语句,并且只读(先检查语句开头,再设 `PRAGMA query_only`)。查询不会改动工作数据框。
- 返回:结果是 1 行 1 列时给一个标量;其他情况给列名和行,最多 1000 行,超出会标记为截断。
- 例子:`SELECT region, AVG(delivery_days) AS mean FROM data GROUP BY region`。
- 限制:SQLite 没有统计函数,**不能算 t 检验或 p 值**(这些交给 `statistical_analysis`)。数字列里如果有文字,必须写 `CAST`;`CAST('unknown' AS REAL)` 会变成 0,SQL 不会报错。
- 范围:只有一张表,数据是用户给的 CSV 的内存副本。它不是连接真实的数据库,也不做多表连接。是否改成 SQLite 文件还没有决定(第 11 节)。
- 真实运行的情况:T10 的一次运行里,模型用 SQL 去复算一个 p 值(`check_of=6`),因为没有 t 分布函数而报错。之后工具描述里写明了这个限制,但新描述还没有用真实模型检验过。

**不是每个任务都要用五个工具。** 时间线只如实显示 agent 实际走过的步骤。

---

## 7. 验证与修订(简述)

- **步骤验证**(每个工具结果):执行是否报错 / `r`∈[-1,1]、`p`∈[0,1]、数值有限 / Pearson 和均值的独立重算 /
  Python 结果是否 None、NaN、空 / **去重敏感性**(去重后结果变了记为"不稳定",除非代码里已经 `drop_duplicates`,或者调用里写了 `keep_duplicates=true`:
  这表示题目要求按原样统计重复行,是 agent 明确做出并被记录下来的决定)。
- **交叉检查**(`CrossCheckStrategy`):模型可以用另一个工具(通常是 `sql_analysis`)重新算一遍同一个结果,并在调用里写
  `check_of`=那个结果的步骤编号。系统自动比较两边的数字,相对误差在 1e-6 以内算一致。两边可以是一个数、一组带名字的数(Series、dict)或一张表:
  ① 两边有同名的数(分组标签、单行表的列名)时,只比较同名的数,它们必须一致;
  ② 没有任何同名的数时按数值比较:数字较少的一边,每个数都必须在另一边出现。
  不一致就是"失败",并在原因里写明两个值。引用的步骤不存在、不在这一步之前、任一边没有数字,或者两边都是多个没有名字的数且配不上对,记为"未能检查"。
  这个比较不用模型判断。它是**可选的**:模型自己决定要不要检查。不能用于 p 值(SQL 没有统计函数)。
  失败后的修订标签是 `resolve_cross_tool_disagreement`。
  局限:如果两次计算是按同一个错误理解写的,两边会一致,检查发现不了(真实运行 T08 就是这样)。
- **最终答案检查**(三条):
  ① 有工具分析支撑;
  ② **答案溯源**(2026-10-11 起):模型提交答案时要写 `source_steps`,说明答案出自哪几步。代码去核对:这些步骤是否存在、
  是否真的返回了答案里的数字;再看"来源链"(这些步骤,加上之前改过数据且没被撤销的步骤)上有没有失败、不稳定或没解决的交叉检查不一致。
  数字只出现在别的步骤里 → 来源冲突,驳回;没有声明,或对不上 → "来源未确定"(未能检查),答案照常返回但不标为通过;
  来源链以外的失败不影响答案;上游清洗步骤如果只是"自己没有结果可查"(返回 None),只做记录,不拉低答案的结论;
  ③ **数字溯源**:答案里的数字必须是某个步骤返回的。写在代码里的常量不算;题目里给出的数字可以复述,但不算计算结果。
  失败或不稳定 → 答案被驳回(页面上是一个红色的 "Answer rejected" 步骤),agent 回去继续分析。
  页面上答案下面有一行来源说明,分开写"模型声明的"和"系统核实的";没有声明时写"Source undetermined",并注明推断出的步骤只是猜测。
  **检查通过只说明答案能追溯到执行过的步骤,不说明答案正确。**
- **五种检查结论**(2026-10-11 起):每条检查的结论是 失败 / 不稳定 / 未能检查 / 通过(已披露敏感性)/ 通过 之一,多条检查合并取最差的。
  只有"失败"表示有证据说明结果有问题;"不稳定"表示结果依赖一个没说明的数据处理选择(比如去重后结果会变);"未能检查"表示检查没法做,不代表结果错。
  检查通过不等于答案正确,所以界面上写的是 "Checks passed",不是 "Verified"。详见 `docs/design/RELIABILITY.md` 第 5 节。
- **修订**:`Reviser` 只限制次数并贴策略标签,真正的"换方法"由模型读到原因后自己完成。次数分两个额度:
  工具报错最多重试 2 次,检查结论(失败、不稳定)最多修订 2 次,互不占用。"未能检查"不引起修订。
  步骤上额度用完时,这一类重试不再批准(也不再计数),模型会在状态里看到提示,但运行不会因此结束,它仍可以在步数上限内换一条路;
  答案上额度用完时,答案照常返回并标明结论。
- **失败步骤的数据改动会被撤销**:一步的检查结论是"失败"时,它对工作数据框的改动不生效,后面的步骤读到的是它运行之前的数据。
- 验证覆盖还很窄:`ttest_ind`、卡方、检查和画图的结果目前只查报错和范围。
- **还没有证据说明验证驱动的修订有用。** 2026-10-06 的 19 次真实运行里,检查从未纠正过一个错误结果:
  23 次检查失败中 6 次是工具报错,6 次是交叉检查的格式问题(后来已修,离线重查全部通过),3 次是去重敏感,8 次是连带驳回答案。
  交叉检查在 19 次运行中的 10 次里被模型用到。

---

## 8. 四个基线(界面可选,也是实验的对比对象)

项目要回答的问题是:**动态选工具、验证、修订,是否提高准确率、稳健性和效率。** 为了回答它,我们把同一个 agent 框架做成四个递进的系统。每个系统都是 `configs/experiment.json` 里的一条记录,界面下拉框选的就是这四条。

| 编号 | 界面里的名字 | 系统名 | 怎么运行 | 它用来对比什么 |
|---|---|---|---|---|
| **B1** | LLM without tools | `no_tools` | 把问题和表格前 20 行直接交给模型,模型只靠推理回答。不写代码,不调用任何工具。 | 不借助工具,模型能做到什么程度。它是"工具到底有没有用"的下界。 |
| **B2** | Fixed tool-use agent | `fixed_no_verification` | 工具顺序**由人预先固定**:先 `data_inspection`,再 `python_analysis`,然后回答。模型只负责填写工具参数和最终回答,**不根据中间结果改变工具**。 | 不做动态选择时的表现。它和 B3 的差距,就是"自适应选择"带来的收益。 |
| **B3** | Dynamic tool use, no verification | `dynamic_no_verification` | 和完整系统一样,由 agent 每一步根据当前状态**自己选工具**;但结果不做验证,失败也不修订。 | 只有动态选择、没有验证时的表现。它和 B4 的差距,就是"验证 + 修订"带来的收益。 |
| **B4** | Proposed adaptive agent | `full_system` | 动态选工具;对每个工具结果和最终答案做可执行的验证;验证失败时修订,回到工具选择。 | 完整方案。也是界面的默认选项。 |

注意几点:

- **谁来选工具**:只有 B3 和 B4 由 agent 选工具。B2 的工具顺序是实验者写死的,这正是这个基线的定义。B1 根本不用工具。
- **B2 的固定顺序**(`data_inspection → python_analysis`)是一个标准的"先看数据、再计算"流程,也是动态 agent 在真实运行中实际走的路径。所以对比的是"在这条基础路径之上,自适应带来什么",而不是拿一个故意设计得很弱的基线。
- **界面上的一次运行不是实验结论。** 实验要用 `scripts/run_eval.py` 跑全部任务、每个系统重复多次,再算指标。界面只用于看单次运行的轨迹,帮助理解系统在做什么。
- **界面怎么选的**:界面读取 `configs/experiment.json` 里的 `ui_systems`(目前是上面四个)。后端的 `GET /api/systems` 把它们列出来,`POST /api/analyze` 带上 `system` 字段即可运行其中一个。四个系统都由 `evaluation/runner.py` 的 `build_system` 构造,实验和界面用的是同一段代码。
- **其余的消融格子**:2×2 实验里的另外两格(`fixed_verification`、`dynamic_verification_no_revision`)和"完整系统去掉修订"的设置也在同一个配置文件里,可以通过 API 的 `system` 字段运行,但不在界面下拉框里。
- **请求里的覆盖项**:`config` 字段可以在一次运行中临时修改 agent 的设置(比如 `verification_enabled`),不会改动配置文件。B1 没有 agent 设置,所以不接受覆盖项。

对比的读法:

| 比较 | 回答的问题 |
|---|---|
| B1 vs B2/B3/B4 | 工具本身有没有用 |
| B2 vs B3 | 自适应选工具有没有用 |
| B3 vs B4 | 验证和修订有没有用 |
| 2×2 的四格 | 选择方式和验证的单独效应与交互效应 |

四个系统的开关一览(对应 `AgentConfig`):

| 编号 | 用工具 | 谁选工具 | 检查 | 修订 |
|---|---|---|---|---|
| B1 | 否 | 无 | 否 | 否 |
| B2 | 是 | 实验者写死的顺序 | 否 | 否 |
| B3 | 是 | agent 每一步自己选 | 否 | 否 |
| B4 | 是 | agent 每一步自己选 | 是 | 是 |

目前的运行状态(2026-10-11):

- **只有 B4 真实运行过**,19 个开发任务各 1 次(2026-10-06)。B1、B2、B3 和消融格子都还没有跑,所以现在没有任何对比数据,不能说"B4 比 B3 好"。
- 检查机制计划扩展(见 `docs/design/RELIABILITY.md`)。扩展后在 B4 这一档里再分四种配置:V0 不检查(就是 B3)、V1 现有的 8 条检查(就是今天的 B4)、V2 加上扩展的程序化检查、V3 再加默认关闭的语义审查。
- 检查逐条的实现状态见 `docs/design/VERIFICATION_REGISTRY.md`。

---

## 9. 一个真实的运行例子

后端接真实 DeepSeek,内置样例数据,任务"Electronics 和 Grocery 的满意度是否有显著差异?给出 Welch t 检验 p 值":

| 步骤 | 工具 | 发生了什么 |
|---|---|---|
| 0 | 任务理解 | 目标:判断满意度差异是否显著并报告 p 值 |
| 1 | `data_inspection`(`aspect=quality`) | 候选相关度:检查 0.95、python 0.7、统计 0.6、可视化 0.3;发现 sales 和 satisfaction 各有 1 个缺失 |
| 2 | `python_analysis` | 按部门统计计数、均值、标准差、缺失数 |
| 3 | `statistical_analysis` | `ttest_ind`,得到 p = 0.000506 |
| 4 | 最终答案 | 引用了工具输出里的数字,验证通过 |

共 5 次 LLM 调用,约 1.3 万 token,约 16 秒。同一个任务再跑一次,步骤可能略有不同,这是真实模型的正常现象。

**加入 SQL 之后的两次真实运行**(完整系统,`dirty_sales.csv`,2026-10-05):

| 任务 | 工具序列 | 修订 | LLM 调用 / prompt token | 答案 |
|---|---|---|---|---|
| T10 | 4 次 `data_inspection` → `python_analysis`(1 次报错)→ `python_analysis` → `sql_analysis`(报错) | 2 次,都是执行报错 | 10 / 36,398 | 0.709845,正确 |
| T17 | `data_inspection` → `python_analysis` → `statistical_analysis` | 0 | 5 / 15,024 | 0.810595,正确 |

从这两次运行看到三件事:

- T10 开头的 4 次 `data_inspection` 参数不同(overview、schema、describe、quality),内容大部分重叠,浪费了调用和提示词长度。
- B2、B3 在这两个任务上也答对了,所以这两个任务区分不出四个基线。
- T10 里模型确实尝试了交叉检查,但选了 SQL 算不了的量(p 值),查询报错。

---

## 10. 想完善某个功能?去哪里改

| 你想做 | 去哪个文件 |
|---|---|
| 改模型每步能看到什么信息 | `agent/state_view.py`;每个结果的长度上限在 `agent/state.py` 的 `MAX_OBSERVATION_DATA_CHARS` |
| 改"如何指示模型选工具"(提示词) | `agent/selector.py` 的 `_SELECTION_SYSTEM_PROMPT` 和 `build_prompt` |
| 改选择的校验规则 | `agent/selector.py` 的 `_parse_and_validate`、`_repeats_failed_action` |
| 改工作数据框的规则(清洗结果如何传给后续工具) | `agent/state.py` 的 `set_working_dataframe`;`agent/executor.py`;`tools/python_analysis.py` 里判断 `df` 是否被替换 |
| 改四个基线的定义或界面选项 | `configs/experiment.json`(`systems`、`ui_systems`);构造逻辑在 `evaluation/runner.py` 的 `build_system` |
| 改 SQL 工具(允许的语句、行数上限、给模型的说明) | `tools/sql_analysis.py`:`read_only_error`、`MAX_ROWS`、`description` |
| 改交叉检查(容差、哪些结果能比较) | `agent/verifier.py` 的 `CrossCheckStrategy`;提示词里的那句话在 `agent/selector.py`;修订标签在 `agent/revision.py` |
| 改某个工具的行为或它给 LLM 看的结果 | 对应的 `tools/*.py`,尤其是 `describe_result` |
| 增加验证检查(如统计检验的独立重算、离群值检查) | `agent/verifier.py`(继承 `VerificationStrategy`,加到 `Verifier.__init__`);最终答案检查在 `agent/answer_checks.py` |
| 改修订行为 | `agent/revision.py`(次数和标签);真正的恢复质量取决于状态里给模型看的内容 |
| 改数据质量发现的提取 | `agent/state_update.py` |
| 改主循环、开关、终止条件 | `agent/core.py` |
| 改页面每一步显示的内容 | 数据:`agent/trajectory.py` + `backend/api/schemas.py`;显示:`frontend/src/components/StepCard.vue` |
| 增加或修改评测任务 | `scripts/build_tasks.py`,改完运行 `python scripts/build_tasks.py`(不要直接改 JSON) |
| 增加评测指标 | `evaluation/metrics.py` |
| 改答案打分规则 | `evaluation/scoring.py` |
| 换 LLM 提供方 | 实现 `LLMInterface`,在 `agent/llm.py` 的 `build_llm_from_env` 里注册 |

改了 API 字段后,重新生成前端夹具:`python -m tests.support.frontend_fixture`。

---

## 11. 已知问题与待决定事项

**已知问题**

1. **工具之间的数据传递已经修好**(工作数据框,见第 6 节 ②),**交叉检查也已经实现**(第 7 节)。但交叉检查是可选的,真实运行里还没有成功比较过一次;多数任务仍然主要由 `python_analysis` 完成。
2. `python_analysis` 只记录"形状变化"的原地修改;只改已有列的值不会被记录,之后的检查也读到修改后的数据。
3. 验证覆盖窄;去重敏感性是启发式。题目要求统计重复行时,模型需要在调用里写 `keep_duplicates=true`(也可以用 `disabled_verification_checks` 整体关掉这条检查)。
4. 提示词随步数线性增长(所有已完成动作都保留)。
5. 模型自报的候选分数、"解读"、`llm` 来源的发现都没有经过核实。
6. 重复失败护栏只拦截完全相同的**失败**调用。**成功的重复调用不会被拦截**,也没有指标统计"没有带来新信息的步骤"(例子见第 9 节 T10 的 4 次检查)。
7. 只导出最终的分析状态,不是每一步之后的快照。
8. 真实模型即使 temperature=0 每次运行也可能不同,评测需要重复多次。
9. **评测任务现在全部基于合成的 `dirty_sales.csv`**。proposal 规定的 40 个任务(基于公开数据集,另有约 10 个改编自 DSBench)还没有建立,这是下一阶段的主要工作。
10. **验证驱动的修订还没有被证明有用**(第 7 节)。需要找到或构造能触发验证失败的任务。
11. **五个工具不覆盖全部分析任务**:没有回归、ANOVA、非参数检验、时间序列;只有单表,没有多表连接;不从外部取数;所有数据都在内存里。
    proposal 的五类任务里,"趋势与根因"目前只能做到分组比较。
12. **"与外部环境交互"只做到一部分**:工具确实执行代码、读写数据、输出图片,但数据是用户启动时给的,SQL 查的也只是内存里的 CSV 副本。
13. 评测设置还是草稿:`repeats` 是 1,没有置信区间,数值容差没有按 proposal 的 5% 统一。

**最近三个待决定的问题**(2026-10-05 提出,还没有答复)

1. 是否拦截成功的重复调用?建议:参数相同且工作数据框没变,就拒绝执行,让模型换一个做法。
2. 交叉检查保持可选,还是对最终答案里的标量自动复算?自动更可靠,但每个任务多花调用。
3. SQL 继续用内存副本,还是改成真正的 SQLite 文件?内存副本够用;文件版本更能体现"与数据库交互"。

**需要团队决定**(`docs/design/DECISIONS.md`)

D1 已决定:基线 2 的固定工具顺序为 `data_inspection → python_analysis`。D2 固定策略加验证时是否开启修订、
D3 每个结果给模型看多少字符、D4 验证的严格程度、D5 基线 1 能看到多少行数据、D6 答案打分规则、
D7 指标定义、D8 评测任务集是否足够(现在 19 个,proposal 计划 30–50 个)、D9 种子/重复次数/步数上限。

---

## 12. 常用命令

```powershell
# 后端(真实 DeepSeek;.env 里已配置)
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --port 8000
# 前端
cd frontend; npm run dev          # 浏览器打开 http://localhost:5173
# 测试
.\.venv\Scripts\python.exe -m pytest        # 后端
cd frontend; npm test                       # 前端
cd frontend; npm run build                  # 前端构建
# 重新生成数据和任务
.\.venv\Scripts\python.exe scripts\generate_dirty_dataset.py
.\.venv\Scripts\python.exe scripts\build_tasks.py
# 评测(还没有正式跑过;需要先准备好 .env)
.\.venv\Scripts\python.exe scripts\run_eval.py --limit 3 --systems full_system
```

用 AI 协助开发时,请让它先读 `docs/design/ARCHITECTURE.md` 和 `workrule.txt`,不必重新遍历整个项目。
