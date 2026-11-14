# Gemini 连通检测结果（2026-11-13）

用户授权检测，预登记见 GEMINI_PILOT_PREREG_B.md。当前分析模型deepseek-flash，审查模型gemini-4-hydrogen。

## 实际执行

- 沙箱内一次Gemini JSON检测：APIConnectionError，没有HTTP响应。
- 获准联网后一次JSON检测：Google返回HTTP 400 BadRequestError。
- 一次只读模型列表诊断：同样HTTP 400，错误体明确为 INVALID_ARGUMENT / Please pass a valid API key。

未输出或记录任何密钥值。模型列表失败说明当前鉴权即失败，不能据此判断所选模型是否可用，也不能判断SDK参数是否被模型支持。

## 结果

16次对照试跑尚未开始，DeepSeek分析运行数0，成功的Gemini生成数0，无有效用量回执。没有表现比较数据，不能声称双agent变好或变差，也不能用HTTP失败算任务答错。平台最终账单未查询，不能据此承诺所有失败请求绝对不收费。

## 下一步

用户需要在Google AI Studio检查/重新创建Gemini Developer API密钥，替换本地.env中的GEMINI_API_KEY。不要发送密钥到聊天。检查不是OpenAI密钥或Vertex服务账号凭据，并确认该Google Cloud项目的Gemini API及密钥限制允许调用。修复后先重做一次连通检测，成功后按原登记进行16次试跑；不在鉴权失败状态继续发请求。

未改变题目、评分、模型配置或提示词；未执行新分析实验，未重跑旧40题。

## 服务商澄清更新

用户随后说明密钥来自 https://gemini-api.cn/keys ，不是Google AI Studio。先前请求发到Google官方地址，不能据此判定该第三方平台签发的密钥失效，也不能把其“无限制”解释成故障原因。应使用发行平台指定的OpenAI兼容Base URL和模型ID；官方Google价格也不适用于其转售账单。

网页工具无法访问该平台首页及keys页，搜索未取得可确认的文本接口文档。已请用户提供接入文档URL或Base URL及模型ID，未猜地址发送密钥。接入代码新增可选GEMINI_BASE_URL，未填写时仍默认Google官方地址。该修正尚未真实请求第三方平台。

## 再次检测

用户随后填写GEMINI_BASE_URL=https://gemini-api.cn、GEMINI_MODEL=qwen并授权重试。根路径下模型请求连接失败。无密钥网络诊断确认DNS可解析、首页HTTP200、`/v1/models`返回JSON HTTP401，说明实际API路径为/v1。使用用户平台密钥请求该已确认路径成功解析为模型列表，但返回0个模型，未列出Gemini或qwen；这不等于已证明任何生成模型有权限。

已仅把本地.env的GEMINI_BASE_URL修正为https://gemini-api.cn/v1，未修改密钥或模型名。qwen不是Gemini家族名称，也未出现在列表中，因此未发起生成和16次比较。需用户提供平台支持的精确Gemini模型ID或调用文档；空列表也可能是平台不提供模型枚举，不能直接判定账户没有任何模型权限。未取得有效生成或性能改善证据。
