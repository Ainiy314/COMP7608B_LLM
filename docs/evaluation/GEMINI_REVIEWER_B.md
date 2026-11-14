# DeepSeek 分析者 + Gemini 独立审查者（2026-11-13）

状态：用户授权接入，代码为 v6 候选，尚未打标签/提交/进行真实 Gemini 请求。旧版 v5 配置保持可运行。目标是检验是否改善结果，不预设新模型一定有效。

## 用户只需配置密钥

打开仓库根目录 `.env`（不要改 `.env.example`），保留原 DeepSeek 配置，新增：

```dotenv
GEMINI_API_KEY=在Google_AI_Studio申请的密钥
GEMINI_MODEL=gemini-4-hydrogen
EXPERIMENT_CONFIG=configs/experiment_gemini_reviewer.json
```

该密钥用于 Google AI Studio / Gemini Developer API，不是 Vertex AI 服务账号。密钥不发到聊天、不提交。模型可改为自己账户有权限使用的文本模型；默认采用当前官方兼容接口示例的 gemini-4-hydrogen。

`EXPERIMENT_CONFIG` 供网页读取，重启后端后，在系统选项中选择 **B4 + Gemini independent reviewer (v6 candidate)**。选择原 full_system_v5 时不初始化或调用 Gemini。不要把 LLM_PROVIDER 改成 gemini：主分析者仍使用现有 DeepSeek。REVIEWER_PROVIDER 环境变量不是必须，实验系统已显式指定 gemini。

## 已实现的行为

- Gemini 通过 Google 官方 OpenAI 兼容端点发送请求，显式使用独立 GEMINI_API_KEY；不复用 DeepSeek 密钥或基址。
- 只有候选审查开启且出现敏感性候选结果时，才调用审查者。它看题目、两个结果和差异行事实，不看分析者推理或标准答案。
- Gemini JSON 输出、reasoning_effort=low、max_tokens=4096；审查失败记录为错误，不强制替换分析者答案。4096 是输出请求限制，不是全批费用上限。
- 分析者仍作最终选择；分别记录 Gemini 模型ID、调用用量和审查选择；单次run总成本及评测汇总包含独立审查调用。
- 新配置同时保留 full_system_v5 控制组和 full_system_v6_gemini 实验组。旧历史实验结果不能直接当作当前 DeepSeek 模型上的控制组。

## 验证和正式测试

已完成mock客户端与独立角色测试，没有通过测试发起 Gemini 请求。首次执行需先确认模型实际权限和单次用量，再估算预算并征得真实调用同意。用户当前只授权接入，没有授权直接跑40题。

在真实实验前固定：8道规则不完整题×3次；比较无审查者与Gemini审查者，必要时再加同模型审查者对照。保留全部失败、错误和审查后仍未采纳的记录；报告错→对、对→错、审查选择正确率、分析者采纳率、模型费用和延迟。题目清洗政策及图表评分的已知争议沿用TASK_REVIEW_B.md，不修改评分去追求提升。

手动触发网页分析或执行run_eval都会产生真实请求；仅保存.env不会调用API。正式执行命令需在预算确认后使用独立输出目录。后续如批准正式实验，再登记freeze-v6并保存代码版本/配置/输入哈希，不覆盖旧版结果。

## 本轮修改记录

- agent/llm.py：Gemini客户端和reviewer工厂。
- agent/core.py：独立模型注入、审查日志及总用量合并。
- evaluation/runner.py：仅为开启候选审查的系统构造reviewer。
- scripts/run_eval.py：评测汇总包含独立reviewer用量，不双计同客户端审查。
- configs/experiment_gemini_reviewer.json：对照和实验系统。
- tests/test_gemini_reviewer.py：独立角色、密钥隔离、请求限制、用量合并的离线测试。

第一次定向测试45通过、1失败：既有网页测试读取本地.env的真实DeepSeek设置并尝试连接，返回Connection error；未涉及Gemini。随后显式设LLM_PROVIDER=mock，整套后端586通过（新增前三条测试），6条既有数据类型/常量相关警告。之后为汇总用量新增一条测试，另行定向验证结果见后续更新。

官方接入依据：https://ai.google.dev/gemini-api/docs/openai （Google端点、密钥、JSON及推理配置）；模型目录：https://ai.google.dev/gemini-api/docs/models 。尚未核验账户权限、联网连通或收费，不宣称已能在线运行或已改善正确率。

最终定向验证：显式mock环境下，Gemini审查、评测runner、验证工具相关56项测试全部通过。`git diff --check`通过。未修改用户密钥、未发起真实Gemini请求、未commit/push。先前后端全套586通过后新增的是汇总用量测试，未重复运行整套；汇总实现已由最终定向测试覆盖。

## 第三方服务商配置补充

用户确认实际使用gemini-api.cn签发的密钥。此时应在.env额外填写 `GEMINI_BASE_URL=平台文档给出的OpenAI兼容地址`，并将GEMINI_MODEL改为该平台支持的精确模型ID。不要把控制台 `/keys` 页面当作API Base URL。当前正在等待平台文档或用户复制这两项，代码已支持自定义基址；不猜测 `/v1` 路由或沿用Google默认模型。转售服务的账单、配额及模型实际映射以平台为准，实验记录应披露此渠道。
