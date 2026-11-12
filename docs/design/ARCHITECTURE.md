# 系统架构（最终版，第五轮，2026-11-13）

读者：组员、想读代码的人。描述**当前代码**（最终版本，标签 `freeze-v5`）。各轮的变化见 `docs/team/ITERATIONS.md`；第一到三轮的设计记录在 `docs/archive/`。验证部分的细节见 `docs/design/RELIABILITY.md`。

## 1. 系统做什么

用户用自然语言问一张表格的问题。agent 在一个循环里**自己决定下一步做什么**：看当前分析状态，从 6 个工具里选一个、填参数，执行，把结果写回状态，再决定下一步，直到给出答案。

```
任务理解 → ┌─ 看状态 → 选一个动作（工具或答案）→ 执行 → 更新状态 ─┐ → 发布前自查 → 答案 + 可靠性标记
           └─────────────────────── 循环（最多 8 步）──────────────┘
```

和固定流程的区别：每一步用什么工具、要不要验证、什么时候回答，都由模型根据状态决定；系统负责执行、记录、护栏和发布前把关。

## 2. 主循环（`agent/core.py`）

1. **任务理解**（`agent/understanding.py`）：一次模型调用，写出目标、预期输出、可能需要的操作。
2. **每一步**（最多 `max_steps` = 8）：
   - 选择（`agent/selector.py`）：模型读状态（`agent/state_view.py` 渲染），给每个可用工具打分（相关性、可靠性、成本），选一个动作并填参数，写一句对上一步结果的解读。
   - 执行（`agent/executor.py`）：唯一调用工具的地方；记录观察、每一步用的数据快照、工作数据的变更。
   - 状态更新（`agent/state_update.py`）：从数据检查结果里提取数据质量发现。
   - **护栏**（`agent/verifier.py`，B4 和消融系统）：工具报错、统计量越界或为 NaN/无穷、Python 结果为空或 NaN、统计结果用另一套公式重算不一致。失败时进入修订（`agent/revision.py`），把原因写进状态，交回模型重新选择；工具报错和检查失败各有 2 次额度。
3. **答案**：模型提交答案、来源步骤和计算说明。答案检查照常运行并记录，第四轮不驳回（`answer_checks_blocking=False`）。
4. **发布前自查**（B4，`_hold_for_review`）：见 `RELIABILITY.md` 第 4 节。最多停一次。
5. **可靠性标记**（所有系统，`agent/coverage.py` 的 `reliability_flag`）：附在被接受的答案上。

## 3. 工具（`tools/`）

| 工具 | 做什么 | 谁有 |
|---|---|---|
| `data_inspection` | 列类型、缺失、重复、文本型数字、3 倍 IQR 以外的值、负值 | 全部有工具的系统 |
| `python_analysis` | 在沙箱里跑 pandas/numpy/scipy 代码，可以改工作数据 | 同上 |
| `sql_analysis` | 只读 SQL（SQLite） | 同上 |
| `statistical_analysis` | t 检验、Pearson、卡方、均值区间，并记录方法前提诊断 | 同上 |
| `visualization` | 画图，记录画图用的数据 | 同上 |
| `verification` | 收集证据：敏感性（换一种数据处理重放某一步）、范围核对、换工具重算。不改工作数据，不判断对错 | **只有 B4 和带验证的消融** |

工具卡片（`Tool.spec()`）是模型看到的全部工具说明。所有动态系统共用同一段系统提示词；系统之间只在工具列表和控制流开关上不同（见第 5 节）。

## 4. 状态和记录

- `AnalysisState`（`agent/state.py`）是 agent 的工作记忆：任务、目标、已完成的动作和结果、数据质量发现、失败的尝试、检查状态、工作数据。每一步的决策都从它渲染出来。
- 运行记录（`to_log_dict`）包含全部观察、选择、检查、修订、答案尝试、可靠性标记、自查和审查记录；评测和网页都只读它。
- 网页用的步骤轨迹由 `agent/trajectory.py` 生成。系统自己发起的检查以“Run by the system”标出；被自查停下的答案显示为“Held for review”。

## 5. 系统（实验的比较对象）

当前配置 `configs/experiment_v5.json`（网页默认读它；`EXPERIMENT_CONFIG` 环境变量可改）。正式实验用到的系统：

| 系统 | 选择 | 验证工具 | 护栏 | 发布前自查（含系统做敏感性） | 结果 |
|---|---|---|---|---|---|
| B1 `no_tools` | 无工具，看前 20 行直接回答 | – | – | – | 18.3% |
| B2 `fixed_no_verification` | 固定：数据检查 → Python | – | – | – | 58.3% |
| B3 `dynamic_no_verification` | 动态 | 无 | 无 | 无 | 82.5% |
| 固定 + 验证 `fixed_verification_v4` | 固定：检查 → Python → 验证 | 有（参数由模型填） | 有 | 无 | 54.2% |
| B4 去掉自查 `full_system_v4_no_review` | 动态 | 有 | 有，修订 | 无 | 84.2% |
| B4 第四轮 `full_system_v4_auto` | 动态 | 有 | 有，修订 | 有 | 81.7% |
| **B4（最终）`full_system_v5`** | 动态 | 有 | 有，修订 | 有；被停下的答案不再显示为“被检查驳回” | **85.8%** |
| B3 / B4 删掉指令（消融，8 题）`*_noinstr` | 同 B3 / B4 最终版，删掉共用指令“按题目的要求处理数据问题” | | | | 5/24、6/24 |

B1、B2 的结果来自 formal-v2；B3、固定 + 验证、B4 去掉自查、B4 第四轮来自 formal-v4（`configs/experiment_v4.json`）；最终 B4 和消融来自 formal-v5。试跑用过的版本（`full_system_v4`、带审查者的 `*_reviewer`、`full_system_v4_no_revision`）仍在 `configs/experiment_v4.json` 里，不进正式结果；审查者（多 agent）留给 B 评估。formal-v2 的配置是 `configs/experiment.json`（标签 `freeze-v2`），第三轮 A7 试跑的配置是 `configs/experiment_v3.json`。

## 6. 网页和接口

- 后端 FastAPI（`backend/api/`）：`/api/systems`、`/api/analyze`、`/api/runs`。每次运行存进 `outputs/runs/`（`RUNS_DIR` 可改）。
- 前端 Vue 3（`frontend/`）：选系统和数据集，逐步展开每一步（选择理由、候选工具评分、参数、结果、检查、修订），答案卡片显示可靠性标记、自查事实和审查意见；历史页可回看保存的运行。

## 7. 评测（`evaluation/`、`scripts/`）

- 任务：`data/benchmark_tasks.json`（40 题，由 `scripts/build_benchmark_tasks.py` 生成，不手改）。
- 运行：`scripts/run_eval.py --config <配置> --out <目录>`；评分只看 `FINAL_ANSWER:` 一行（`evaluation/scoring.py`），画图题按画图调用的结构和数据评。
- 汇总：`scripts/report_results.py`（结果表和图）、`scripts/iteration_metrics.py`（迭代指标：首答 → 终答、验证使用、候选选择、自查、审查者、可靠性标记）、`scripts/diagnose_checks.py`（formal-v2 诊断）、`scripts/rescore_eval.py`（离线重评）。

## 8. 实验设计决定（代码里标为 `DECISION[Dn]`）

| ID | 决定 | 现状 |
|---|---|---|
| D1 | B2 的固定顺序 | `data_inspection` → `python_analysis`，模型填参数 |
| D2 | 固定 + 验证是否修订 | 不修订 |
| D3 | 每个工具结果给模型看多少 | 每条约 800 字符（`MAX_OBSERVATION_DATA_CHARS`） |
| D4 | 检查的松紧 | 第四、五轮答案检查不驳回；每步去重检查关闭 |
| D5 | B1 看多少行 | 20 行 |
| D6、D7 | 评分和指标定义 | `evaluation/scoring.py`、`evaluation/metrics.py`，报告第 6 章 |
| D8 | 任务集 | 40 题，B 正在复核 |
| D9 | 重复次数、步数、修订额度 | 3 次、8 步、检查 2 次、工具报错 2 次 |

## 9. 测试

后端 `tests/`（`.venv/Scripts/python.exe -m pytest -q`，不调用真实模型）；前端 `frontend/`（`npm test`）。第四轮的测试在 `tests/test_verification_tool.py`。

## 10. 仍然存在的问题

- **模型的字面理解倾向**：题目没写清洗规则时，模型（和同模型的审查者）倾向于照原样计算，哪怕它认出了无效值（`docs/evaluation/ROUND4_TRIALS.md`）。这是规则不完整题正确率低的主要原因，系统只能部分缓解。
- **数据检查不懂业务含义**：按统计规则报警，认不出“在合理范围内但无效”的值（如超出 0–20 分但不极端的成绩）。范围核对需要模型自己给出范围。
- **护栏和答案检查的已知误报**：数字溯源会把换算、引用的数字当成无来源（第四轮只记录，不驳回）。
- **【已在第五轮 `freeze-v5` 修复】被停下的答案显示为“REJECTED（failed verification）”（缺陷，第四轮正式实验后发现）**：第四轮答案检查只记录，但被自查停下的答案仍带着答案检查的结果，状态把它显示成被检查驳回；37 次停下里有 7 次 agent 因此去改来源数字，而不是处理数据问题。修复要改 `agent/state_view.py` 的 REJECTED 一行，并重跑 B4（`docs/evaluation/ROUND4_RESULTS.md` 第 7.1 节）。
- **模型的字面理解倾向**：agent 的理由里反复出现“as the task specifies”；第五轮删掉相关的共用指令后也没有改善（`docs/evaluation/ROUND5_RESULTS.md`），是模型自身的倾向。
- **提交前自查的那段说明是给模型看的文字**：它只陈述代码算出的事实，但仍是一种引导，报告里如实说明（`docs/evaluation/REQUIREMENT_AUDIT.md` 第 6 节）。
- **基准里需要自我纠正的题少**：规则明确的题模型照做即可，见 `REQUIREMENT_AUDIT.md` V5。
- 代码注释里引用的 `RELIABILITY.md` 某节、`DECISIONS.md`，多指第一到三轮的旧版，现存于 `docs/archive/`。
