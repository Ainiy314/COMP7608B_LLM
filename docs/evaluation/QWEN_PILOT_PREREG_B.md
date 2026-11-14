# DeepSeek＋Qwen 试跑事先登记（2026-11-13）

用户提供平台调用说明：qwen-flash，https://gemini-api.cn/v1，Chat Completions，default分组。此前的Gemini试验未成功运行；本次明确改为Qwen独立审查，不作为Gemini结果。密钥沿用用户本地配置，不写入记录。平台实际路由尚无法独立验证，只记录请求模型名和返回标识。

先做一次短JSON连通检测，通过后运行U03、U10、U11、U13、U14、U16、U28、U29，full_system_v5对照与full_system_v6_qwen审查系统各1次，共16次。控制组与审查组使用同一deepseek-flash、题目、评分、预算；候选审查只启用一次，分析者保留最终决定。禁止看到分数后改题、评分或措辞追分；网络/鉴权/模型不存在时先诊断，不重跑答错的题。

预算沿用此前已告知的规模：约32万DeepSeek token，最多8次Qwen审查，每次输出限制4096。第三方“qwen0.8”没有输入/输出单位，不能当作已确认价格；只记录实际用量，不套用Google价格。新模型轨迹可能变化，估算不构成硬上限。不自动扩展到40题或三重复。

结果报告最终正确数、首答→终答改变、审查者选择与采纳、调用错误及用量；16次为探索性流程试跑，不能宣称显著提升。应区分首次计算随机差异与审查触发的纠正。余额政策争议保持原评分，另行披露。

输出：outputs/eval/qwen_pilot_b_20261113；运行完备份backup/eval同名目录。配置configs/experiment_qwen_reviewer.json；候选代码未正式打freeze-v6标签，另保存SHA256清单，不覆盖v5历史。

运行前传输修复：用户提供标准cURL示例后，同一平台qwen-flash检测HTTP200，回复OK（12输入、1输出token）。Python/httpx路径此前10054，因此本实验仅审查者选择REVIEWER_TRANSPORT=curl，密钥/正文通过stdin传递，命令行不含密钥；不调整角色提示或评分。DeepSeek仍为现有SDK路径。传输修复后相关26项测试通过，尚未开始16次模型实验。
