# 项目介绍(给队友的快速上手指南)

**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification**
COMP7608B 大语言模型课程项目。截至 2026-09-20。

这份文档回答四个问题:项目结构是什么、每个文件做什么(按一次分析的调用顺序讲)、agent 怎么选工具、
四个工具各做什么。最后有一张"想改什么 → 去哪个文件"的速查表。英文技术参考见 `ARCHITECTURE.md`。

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

必须遵守的规则(来自 `CLAUDE.md`):只有四个语义工具;代码里不能写死"检查→计算→统计→画图"的顺序;
选哪个工具由 LLM 决定,代码只做校验;不能写针对某个具体任务的逻辑;API key 只走环境变量。

## 2. 整体架构

```
浏览器 (frontend/)          只负责展示后端返回的内容,不含任何推理
   |  HTTP  POST /api/analyze
FastAPI 后端 (backend/api/)   很薄:读数据集、创建 Agent、运行、整理响应
   |
Agent (agent/)              任务理解 → 循环{ 选工具 → 执行 → 更新状态 → 验证 → (修订) } → 最终答案检查
   |
工具 (tools/)               data_inspection | python_analysis | statistical_analysis | visualization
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
| `.env` / `.env.example` | 环境变量:`LLM_PROVIDER`(deepseek/demo/mock)、`DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 等。**不要提交 `.env`。** |
| `backend/api/main.py` | FastAPI 应用。`GET /api/health`、`POST /api/analyze`、静态目录 `/artifacts`(图片)。启动时读取 `.env`。 |
| `backend/api/schemas.py` | 请求/响应的 Pydantic 模型(`AnalyzeRequest`、`AnalyzeResponse`、`TrajectoryStepOut`、`AnalysisStateOut`……)。**改 API 字段先改这里。** |
| `backend/api/service.py` | `run_analysis`:读数据集(`sample` 或上传的 `csv_text`)→ `build_agent`(选 LLM、`AgentConfig`、工具注册表)→ `agent.run` → 组装响应(旧字段 + `trajectory` + `analysis_state` + `answer` + `cost`)。 |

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
| `agent/executor.py` | `ToolExecutor`:**唯一真正调用工具的地方**。检查参数 → 执行 → 计时 → 生成给 LLM 看的紧凑结果 `view` → 写入 state。工具抛异常也会被接住并变成明确的错误结果。 |
| `tools/base.py` | 工具的基类 `Tool`、`ToolSpec`(静态说明和先验)、`ToolResult`,以及 `format_number`、`truncate` 等小工具函数。 |
| `tools/registry.py` | `ToolRegistry`:名字 → 工具,并把工具说明卡提供给选择器。**只注册四个工具。** |
| `tools/data_inspection.py` `python_analysis.py` `statistical_analysis.py` `visualization.py` | 四个工具的实现,见第 6 节。每个工具还实现 `describe_result()`:决定 LLM 能看到结果的哪些部分。 |

### 3.6 更新分析状态

| 文件 | 做什么 |
|---|---|
| `agent/state.py` | **`AnalysisState` 及其记录类型**:`CompletedAction`(做过的动作和结果)、`DataQualityFinding`(数据质量发现)、`Observation`、`VerificationResult`、`RevisionRecord`、`AnswerAttempt`(每一次候选答案)。只做记录,不调 LLM。`MAX_OBSERVATION_DATA_CHARS = 800`(每个结果给 LLM 看多少字符)也在这里。 |
| `agent/state_update.py` | "观察 → 状态更新":从 `data_inspection` 的结构化输出里提取数据质量发现(缺失、重复、文本型数字、离群值、负值);验证因数据问题失败时也记为发现。 |

### 3.7 验证

| 文件 | 做什么 |
|---|---|
| `agent/verifier.py` | `Verifier`。**步骤验证**:执行状态、数值范围、独立重算(仅 Pearson 和均值 CI)、可疑输出(None/NaN/空)、**去重敏感性**(在去重后的数据上重跑代码,结果变了就 FAIL)。**最终答案验证**入口 `verify_final`。 |
| `agent/answer_checks.py` | 最终答案检查:①必须有成功的工具分析支撑;②**数字溯源**:答案里的每个数字必须出现在某个工具输出里(允许四舍五入)。 |
| `agent/numbers.py` | 从自由文本中提取和比较数字(支持逗号、百分号、k/万、科学计数法)。数字溯源和评测打分都用它。 |

### 3.8 修订

| 文件 | 做什么 |
|---|---|
| `agent/revision.py` | `Reviser`:限制修订次数(防止死循环)并给出策略标签(如"用清洗后的数据重算")。**它不选下一个工具**,修订后控制权回到选择器,失败原因已经在状态里了。 |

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
| `evaluation/runner.py` | 读 `configs/experiment.json`,对每个系统 × 每个任务 × 每次重复运行并记录。 |
| `baselines/no_tools.py` | 基线 1:LLM 不用任何工具直接回答。基线 2、3 只是 `AgentConfig` 的不同配置。 |
| `configs/experiment.json` | 实验定义:6 个系统(基线、2×2 消融、去掉修订)、种子、步数上限。 |
| `data/sample.csv` | 内置的 12 行样例(city, department, sales, satisfaction)。 |
| `data/sales.csv` | 早期的小样例(目前代码未使用)。 |
| `data/tasks.json` | 19 个评测任务,**由脚本生成,不要手改**。 |
| `scripts/build_tasks.py` | 生成 `data/tasks.json`;标准答案用代码从 CSV 算出。 |
| `scripts/generate_dirty_dataset.py` | 确定性地生成带缺陷的 `data/dirty_sales.csv`(重复行、文本型 sales、离群值、缺失、无效值)。 |
| `scripts/run_eval.py` | 运行评测的命令行入口(**还没有正式运行过**)。 |
| `scripts/setup.ps1` `run.ps1` `test.ps1`、`setup.bat` `run.bat` | 安装、启动、测试的脚本。 |

> ⚠️ **注意**:`data/dirty_sales.csv` 目前不在项目里(应是被删除或移走了)。重新生成:
> `python scripts/generate_dirty_dataset.py`。多个测试、`data/tasks.json` 和前端夹具依赖它。

### 3.12 测试与文档

- `tests/`:后端测试(`pytest`,271 项)。`tests/support/reactive_llm.py` 是"只根据提示词决策"的测试替身,
  `tests/support/frontend_fixture.py` 生成前端夹具。不需要真实 API key。
- `CLAUDE.md`(项目总规则)、`proposal.markdown`、`project_requirement.markdown`(课程要求)、
  `DECISIONS.md`(待团队决定的实验设计问题 D1–D9)、`README.md`(安装使用)、`ARCHITECTURE.md`(英文技术参考)、
  `workrule.txt`(AI 协作时的工作效率规则)、`explain.md`、`linshi.txt`(团队笔记,非系统代码)。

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
       │   │    是 → 最终答案验证 → 通过:返回 / 失败:记为被驳回,回到循环开头
       │   ├ ToolExecutor 执行工具 → Observation
       │   ├ 状态更新 (新的数据质量发现)
       │   ├ Verifier 验证这一步
       │   └ 失败 → Reviser 记录修订 → 回到循环开头(失败原因已在状态里)
       └ 步数用完 → 尽力而为的未验证答案
    └ 组装响应:trajectory + analysis_state + answer + cost
浏览器渲染:时间线(每步可展开)+ Analysis State 面板
```

---

## 5. Agent 选择工具的逻辑(重点)

**核心原则:LLM 决定,代码只校验。** 代码里没有任何"给工具打分再选最高"的逻辑。

**输入(每一步都重新构造)**:

- 四个工具的**说明卡**:名称、描述、能力、参数格式、必填参数,以及静态的**先验**(`prior_expected_reliability`、
  `prior_estimated_cost`,是我们手写的固定数值,只是给模型参考);
- **当前分析状态**:原始任务、当前目标、当前子任务、已建立的数据质量发现、**每个已完成动作**(参数、状态、
  验证结果、**工具真实返回的结果**、模型自己的解读)、失败或被驳回的尝试、验证状态、被驳回的最终答案。

**模型必须输出(JSON)**:

1. `interpretation`:上一步结果说明了什么;
2. `next_objective`:下一步要达成什么;
3. `candidates`:**对四个工具逐一评估**——相关度、可靠性、成本(都是 0–1)和理由;
4. `selected_tool` + `arguments`(或 `final_answer`)、`confidence`、`reason`。

**代码校验(`agent/selector.py::_parse_and_validate`)**:

- 工具必须存在;必填参数必须齐全;
- **完全相同且已失败的调用不能原样重复**(除非之后有过成功的动作——数据可能变了);
- 分数限制在 [0,1];未知工具的候选被丢弃;
- 违反时把错误告诉模型重问,最多 2 次,仍失败则**明确地**退回 `data_inspection`(理由里写 `guardrail fallback`)。

**为什么这样设计**:研究要检验的是"模型根据状态和观察做选择"是否有价值。如果用固定的成本/可靠性公式决定工具,
就变成了启发式规则,而不是动态选择。候选评估被完整记录下来(还附上先验),之后可以分析模型的判断和先验是否一致。

**"动态"体现在哪里**:同一个任务,不同数据和不同中间结果会产生不同轨迹。简单任务可以是"检查 → 答案",
复杂任务可以是"检查 → Python → 统计 → 可视化 → 答案"。失败后模型会读到真实的报错或验证失败原因并调整。
测试 `tests/test_dynamic_selection_tasks.py` 证明了:工具结果进入下一次决策、报错后工具选择改变、验证失败触发修订。

**基线对照**:`FixedSequenceSelector` 按预设顺序调用工具(顺序**待团队决定**,见 `DECISIONS.md` D1),
LLM 只负责填参数,这样和动态版本的差别只在"选哪个工具"。

---

## 6. 四个工具分别做什么

所有工具都读取同一个 `state.dataframe`,返回 `ToolResult`,并且不会因为预期错误崩溃(错误会作为明确的失败结果返回)。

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
- 隐藏状态问题:`df['x'] = ...` 会**永久修改**共享数据框,`df = df.dropna()` 不会。
- 返回:标量原样给出;Series/dict 给前 20 项;DataFrame 只给形状、列名和前 5 行。

### ③ `statistical_analysis` — 判断差异/关系是否有统计意义

- 用途:Welch t 检验(`ttest_ind`)、Pearson 相关(`pearsonr`)、卡方检验(`chi2_contingency`)、均值置信区间(`describe_ci`)。
- 参数:`test`、`columns`,可选 `group_by`、`groups`、`confidence`。
- **重要局限**:它直接读**原始**数据框。如果列是文本(比如脏数据的 `sales`)会直接报错,而它拿不到 `python_analysis`
  清洗后的数据。所以在脏数据上,模型常常绕过它、直接在 `python_analysis` 里用 scipy 做检验(真实运行的候选评估里
  模型自己写了这个理由)。这是目前最大的架构问题(第 9 节)。

### ④ `visualization` — 用图形帮助理解分布、趋势、关系

- 用途:直方图、柱状图、散点图、折线图、箱线图。
- 参数:`kind`、`x`,可选 `y`、`group_by`。
- 图保存到 `outputs/plots`,页面通过 `/artifacts/...` 显示。
- 因为 LLM 看不到图片,工具**同时返回图背后的数字**:直方图的分箱计数、箱线图的中位数/四分位/离群点、散点图的相关系数、折线图的端点。

**不是每个任务都要用四个工具。** 时间线只如实显示 agent 实际走过的步骤。

---

## 7. 验证与修订(简述)

- **步骤验证**(每个工具结果):执行是否报错 / `r`∈[-1,1]、`p`∈[0,1]、数值有限 / Pearson 和均值的独立重算 /
  Python 结果是否 None、NaN、空 / **去重敏感性**(去重后结果变了就 FAIL,除非代码里已经 `drop_duplicates`)。
- **最终答案验证**:有工具分析支撑 + 答案里的数字都能在工具输出里找到(不是模型心算或编出来的)。
  不通过 → 答案被驳回(页面上是一个红色的 "Answer rejected" 步骤),agent 回去继续分析。
- **修订**:`Reviser` 只限制次数(默认 2)并贴策略标签,真正的"换方法"由模型读到失败原因后自己完成。
  次数用完仍失败时,答案会被返回但标记为 `verified=false`。
- 验证覆盖还很窄:`ttest_ind`、卡方、检查和画图的结果目前只查报错和范围。

---

## 8. 消融与基线开关

| 想要的系统 | `AgentConfig` 设置 |
|---|---|
| 基线 1:不用工具 | `baselines/no_tools.py`(单独的类) |
| 基线 2:固定工具顺序 | `tool_selection_mode="fixed"` + `fixed_tool_sequence`(待定) |
| 基线 3:动态但不验证 | `verification_enabled=False` |
| 完整系统 | 默认 |
| 2×2 的其余格子 / 去掉修订 | `verification_enabled`、`revision_enabled` 组合 |

这些配置写在 `configs/experiment.json`,由 `evaluation/runner.py` 读取。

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

---

## 10. 想完善某个功能?去哪里改

| 你想做 | 去哪个文件 |
|---|---|
| 改模型每步能看到什么信息 | `agent/state_view.py`;每个结果的长度上限在 `agent/state.py` 的 `MAX_OBSERVATION_DATA_CHARS` |
| 改"如何指示模型选工具"(提示词) | `agent/selector.py` 的 `_SELECTION_SYSTEM_PROMPT` 和 `build_prompt` |
| 改选择的校验规则 | `agent/selector.py` 的 `_parse_and_validate`、`_repeats_failed_action` |
| 让统计/可视化工具能用清洗后的数据(**优先级最高**) | 设计"共享工作数据框";涉及 `agent/state.py`、`tools/python_analysis.py`、`tools/statistical_analysis.py` |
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

1. **工具之间不能组合**(第 6 节 ③)——最影响研究结论,统计和可视化工具在脏数据任务上很少被真正选中。
2. `python_analysis` 的数据框修改规则不一致(隐藏状态)。
3. 验证覆盖窄;去重敏感性是启发式,如果某任务本来就要求统计重复行,需要用 `disabled_verification_checks` 关掉它。
4. 提示词随步数线性增长(所有已完成动作都保留)。
5. 模型自报的候选分数、"解读"、`llm` 来源的发现都没有经过核实。
6. 重复失败护栏只拦截完全相同的调用。
7. 只导出最终的分析状态,不是每一步之后的快照。
8. 真实模型即使 temperature=0 每次运行也可能不同,评测需要重复多次。
9. **`data/dirty_sales.csv` 目前缺失**(见 3.11)。

**需要团队决定**(`DECISIONS.md`)

D1 基线 2 的固定工具顺序(**目前为空,固定顺序的系统会拒绝运行**)、D2 固定策略加验证时是否开启修订、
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
# 评测(还没有正式跑过;需要先决定 D1、准备好 .env)
.\.venv\Scripts\python.exe scripts\run_eval.py --limit 3 --systems full_system
```

用 AI 协助开发时,请让它先读 `ARCHITECTURE.md` 和 `workrule.txt`,不必重新遍历整个项目。
