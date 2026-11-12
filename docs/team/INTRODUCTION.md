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

- **系统和实验都已完成**，最终代码标签 `freeze-v5`。五轮迭代各做了什么，见 `docs/team/ITERATIONS.md`；取得了什么，见 `docs/team/ACHIEVEMENTS.md`。
- 最终结果：B1 无工具 18.3%、B2 固定顺序 58.3%、B3 动态选工具 82.5%、**B4 85.8%**。用工具 +40pp，动态选工具 +24pp；B4 比 B3 +3.3pp（显著），但主要不来自自我纠正。
- 主要发现：agent 会主动验证、系统能把数据处理的影响算出来并标出风险答案，但 agent 看到证据后很少改答案（最终系统 120 次里改对 1 次），这是模型自身的倾向。
- 接下来：B 复核基准、写相关工作；C 让系统可运行、做图和幻灯片（`docs/team/WEEK_PLAN.md` 第 5 节）。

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
