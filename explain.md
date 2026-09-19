这里是对一些关键状态/关键文件在哪的讲解

5. State 在哪（动态选择的关键）

agent/state.py 的 AnalysisState(dataclass,第 100 行起)。关键字段:
- task / dataset_info / current_objective —— 任务和数据集信息
- observations: list[Observation] —— 每次工具执行的结构化结果
- tool_selections: list[ToolSelectionRecord] —— 每次选了哪个工具、为什么、四个评分
- verifications: list[VerificationResult] —— 每次验证的 PASS/FAIL、方法、证据
- revisions: list[RevisionRecord] —— 每次修正决策
- events: list[AgentEvent] —— 完整时间线事件日志
- failures / unresolved_questions / intermediate_results

state.to_log_dict() 把整条轨迹序列化成 JSON(供 API/前端/复现实验用),state.summary_for_llm() 是喂给下一次工具选择/修正决策的紧凑文本摘要——下一步选哪个工具,直接依赖这个 state,不是独立猜的。


A. 更贴合 requirement 的措辞
1. 写清用户问题。requirement 强调 "clear user problem" 和 "user-oriented task",而 proposal 现在读起来更像一个研究/评估项目。建议在 Motivation 加 1–2 句说明谁会用它(例如向表格数据提自然语言问题、又需要可信答案的分析者),并强调这是一个可运行的端到端系统,评估只是其中一部分。这样能避开 "model benchmark without an actual application" 的风险。
2. 补一段简短的局限性与风险,例如 LLM 随机性、验证器与生成器的相关性错误、任务规模小。requirement 明确要求讨论 limitations 和 failure cases。
3. 写明使用的 LLM(可用 HKU ITS 的配额),并说明所有系统共用同一模型、同一步数/修订上限和同一批种子,保证对比公平。

B. 方法部分(现在偏概念化)
4. "谁来选工具"要说清。"expected reliability / estimated cost" 目前没说怎么估计。建议写成:由 LLM 基于状态摘要和带成本/可靠性先验的工具描述做选择,并记录选择理由。
5. 工具边界:如果 Python 工具可以执行任意代码,它能包办统计和绘图,"动态工具选择"就会变得没意义。要在 proposal 里明确四个工具各自的职责边界。命名也要与 CLAUDE.md 对齐,把 "numerical computation" 改为 Python Analysis。
6. 验证以可执行检查为主,用独立方法重算、约束检查、跨工具对比,LLM 判断只做辅助。还要说明验证器如何避免与生成器犯同样的错。
7. 写明终止条件:最大步数和最大修订次数。

C. 评估设计(最容易被追问的部分)
8. 数据集要有具体数字:任务总数(建议 30–50 个)、类别分布、注入错误的任务占比、重复运行次数。可以列一张"任务类别 × 受控问题"表。
9. DSBench 子集要保持现实。据我的印象,DSBench 的分析类任务偏 Excel/长上下文,移植成本可能不低。建议把 DSBench 定位为"任务范式参考"加少量子集,自建任务作为主体。
10. 可视化任务怎么打分要定义,比如检查图表类型/数据/坐标轴,或要求给出可核对的结论。另外要写清数值容差和类别答案的匹配规则。
11. 各指标需要可操作的定义:
    - Recovery rate:何时算"初始失败"?需要故障注入或对第一次答案打分来界定。
    - Tool selection appropriateness:建议在每个任务的元数据里标注有效工具集合,再用抽样人工评审来校准。
    - Verification effectiveness:除了检出率,还要报误报率(把正确结果判 FAIL 会浪费步数)。
12. Efficiency 的主张有风险。验证和修订必然增加调用次数,Objective 里说"提升 efficiency"可能被自己的数据推翻。建议改成"每个正确答案的成本 / 准确率-成本权衡",如实报告。
13. 加统计严谨性:多次运行加置信区间(如 bootstrap),因为样本小、LLM 有随机性。