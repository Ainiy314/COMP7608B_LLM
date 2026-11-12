# 项目介绍（组员上手用，2026-11-13）

**Adaptive Data Analysis Agent with Dynamic Tool Selection and Result Verification** — COMP7608B 课程项目。

## 1. 一句话

分析师用自然语言问一张表格的问题；agent 一步一步自己决定用哪个工具（看数据、写 Python、写 SQL、做统计检验、画图、做验证），根据每一步的结果调整，最后给出答案，并标出这个答案依赖了哪些没被核实的数据处理选择。

## 2. 和普通做法的区别

| 做法 | 问题 |
|---|---|
| 大模型直接回答（B1） | 看不到全部数据，编数字 |
| 固定流程（B2：先看数据，再写一段代码） | 遇到需要画图、统计检验、或者意外结果时不会变通 |
| 动态选工具，不验证（B3） | 会变通，但答案依赖一个有争议的数据处理选择时，自己不知道 |
| **我们的系统（B4）** | 动态选工具；可以选择验证（换一种处理重算、核对合理范围、换工具重算）；发布前把关；答案附可靠性标记 |

## 3. 代码在哪

`docs/design/ARCHITECTURE.md` 第 2–4 节按调用顺序列了每个文件。验证部分看 `docs/design/RELIABILITY.md`。

## 4. 现在的进度

- 第一到三轮的系统做过正式实验（formal-v2，720 次运行）：工具 +40pp，动态选工具 +24pp；检查和修订没有提高正确率。复核发现原因是验证由代码自动跑、查的是“前后一致”，而且 B3 的提示词也要求模型交叉检查（`docs/evaluation/REQUIREMENT_AUDIT.md`、`docs/evaluation/CHECKS_DIAGNOSIS.md`）。
- 第四轮（当前代码）改成验证由 agent 选择，并加了发布前自查。第四轮正式实验已完成（11-13，480 次新运行，713 万 token）：B4 81.7%、B3 82.5%（−0.8pp [−5.0, +3.3]）；自查停下 37 次、**没有一次改变答案对错**；agent 主动验证 15/120 次；可靠性标记误报从 48% 降到 22%，检出 64%。原因和下一步见 `docs/evaluation/ROUND4_RESULTS.md`。

## 5. 怎么跑

```powershell
setup.bat                      # 第一次：建虚拟环境、装前后端依赖
run.bat                        # 启动后端和网页
.venv/Scripts/python.exe -m pytest -q    # 后端测试（不调用真实模型）
cd frontend; npm test                    # 前端测试
```

`.env` 里设置 `LLM_PROVIDER`（`deepseek` 用真实模型，`demo` 或 `mock` 不花钱）。详细步骤见仓库根目录的 `README.md`。

## 6. 规则

- 不手改 `data/benchmark_tasks.json`，只改 `scripts/build_benchmark_tasks.py`。
- 真实模型运行先估算 token、得到同意；实验用 `scripts/run_eval.py --out <目录>`。
- 报告里的每个数字要能在结果文件或运行记录里查到。
- `.env` 不提交。
