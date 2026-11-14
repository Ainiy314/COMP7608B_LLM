# OpenAI 独立审查者接入说明（2026-11-13）

状态：操作说明和预算估算，未接入代码、未发送付费请求。

保留 `.env` 的 LLM_PROVIDER=deepseek 及现有 DeepSeek 配置。在本地 `.env` 新增 OPENAI_API_KEY=<自己的密钥>；不写入 .env.example，不提交密钥。建议增加 REVIEWER_PROVIDER=openai、REVIEWER_MODEL=gpt-6.1-sol 作为后续接入配置。这两个 REVIEWER 字段目前代码不会读取，不能把写入配置说成已经启用审查者。

当前 build_llm_from_env 只识别 deepseek/demo/mock；设 LLM_PROVIDER=openai 会报错。CandidateReviewer(self.llm) 仍复用分析模型。要实现异模型审查，应由 A 在 Agent 注入独立 reviewer_llm，接线到 _run_candidate_review，并独立记录其token/延迟/错误。建议通过独立 Responses API 适配器实现，不盲目复用固定发送 temperature=0 的当前 Chat Completions 封装。未建议改分析者模型或为审查者提供标准答案。

先做一次连接检查，再对固定候选和事实做8题×3次=24次盲审，不重跑分析者。现存正式完整候选记录不足，需要从A取得对应运行或另行生成，不能用标准答案冒充分析者候选。交换候选顺序的检查另计请求数。端到端接入和新版本实验需单独登记。

官方参考：
- https://developers.openai.com/api/docs/quickstart
- https://developers.openai.com/api/docs/models/gpt-6.1-sol （标准价格输入$2/百万、输出$10/百万）
- https://developers.openai.com/api/docs/models/gpt-6-luna （输入$0.10/百万、输出$0.50/百万；可用于低价连通检查，不代表其审查能力与Sol相同）

估算假设：每次2000输入token、500计费输出token，不使用缓存折扣或付费内置工具。Sol每次$0.009，24次$0.216，120次$1.08；Luna分别$0.00045/$0.0108/$0.054。若按1500计费输出token预算，Sol为24次$0.456、120次$2.28。思考token也需计入输出用量，实际应先测一条再校正预算。预留$1用于小样本、$5用于120次只是预算建议，不是程序硬上限；不包含重新运行DeepSeek分析者的费用。未查询美元兑人民币实时汇率，因此以美元报价。

验证阶段应记录模型ID、reasoning设置、候选顺序、审查选择、是否可判定、用量及失败。明确区分技术连通性和对项目的实际收益，不能因为一次JSON返回正确就宣称多agent有效。
