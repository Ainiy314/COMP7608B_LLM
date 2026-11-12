# 第五轮：缺陷修复和指令消融（事先登记，2026-11-13）

本文在**跑之前**写定，跑完后不改；结果另写在 `docs/evaluation/ROUND5_RESULTS.md`。背景见 `docs/evaluation/ROUND4_RESULTS.md` 第 5、7 节。

## 1. 两处改动（代码标签 `freeze-v5`）

**A. 缺陷修复（所有系统生效）。** 被发布前自查或审查者停下的答案，不再在状态里显示为“REJECTED FINAL ANSWER（failed verification）”，也不计入“rejected final answers”（`AnalysisState.rejected_answers`）。第一到三轮没有自查，行为不变；第四轮里只影响 B4 被停下的运行。

**B. 指令消融开关（默认关闭，只在下面的消融系统里打开）。** `AgentConfig.data_handling_instruction = False` 时：

- 选择提示词里删掉这一句（不替换成任何别的话）：“If a data-quality finding affects the result the task asks for, handle it the way the task specifies.”
- 状态里数据质量发现的标题从“(facts established so far; decide from the task whether each needs handling)”改为“(facts established so far)”。

删除而不是改写：改写就是新写一句指令，删除不引入任何新措辞。其余提示词、工具、控制流都不变。

## 2. 系统和运行

| 系统 | 内容 | 题目 | 次数 |
|---|---|---|---|
| `full_system_v5` | B4（A + C）+ 缺陷修复，指令保留 | 全部 40 题 | 120 |
| `dynamic_no_verification_noinstr` | B3，删掉指令 | 8 道规则不完整题 | 24 |
| `full_system_v5_noinstr` | `full_system_v5`，删掉指令 | 8 道规则不完整题 | 24 |

B3（指令保留）沿用第四轮正式实验的运行：缺陷修复不影响 B3（它没有被停下的答案），提示词也相同。

共 168 次，估计约 330 万 token（每次约 2 万）。

## 3. 要回答的问题和判定

**问题 1（缺陷修复）：修复后，B4 被停下时还会不会误读？** 统计被停下的运行里，agent 把停下理解为“答案检查驳回”的次数（第四轮 7/37）。修复成功的标准：0 次。同时报告修复后 B4 的成功率、错 → 对、对 → 错，和第四轮 B4 对比（不同代码版本，只作描述，不做显著性检验）。

**问题 2（指令消融）：那句指令是否阻止了 agent 在看到证据后改正？** 只在 8 道规则不完整题上比较（每个系统 24 次）：

| 结果 | 解读 |
|---|---|
| 删掉指令后，B4 出现错 → 对（≥ 2 次），B3 的成功率不升 | 验证机制起作用，但被这句指令压住了 |
| 删掉指令后，B3 和 B4 的成功率都升高（各 ≥ 3 次运行） | 是指令本身让模型照原样计算，与验证无关 |
| 都基本不变（各变化 ≤ 2 次运行） | 是模型自身的倾向，与这句指令无关 |
| 其他组合 | 如实描述，不归入上面三类 |

阈值（2 次、3 次）在跑之前定下；24 次运行的样本很小，结论只作为方向性证据，报告里写明。

**同时报告**：被停下后 agent 的理由里是否还出现“as the task specifies / as recorded”之类的说法；token 和步数。

## 4. 不做的事

- 跑完后不改措辞、不改阈值、不补跑“看起来更好”的版本。
- 不改任务和标准答案（B 的复核独立进行）。
- 删掉指令可能影响规则明确的题，这次不测（只跑 8 道规则不完整题），作为局限写明。
