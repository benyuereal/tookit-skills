# check_closed_loop - module notes (verbatim from scripts/tools/check_closed_loop.py module docstring)

闭环四查：把「产出被下一环消费」变成机器能判的东西。

背景（`updates/handoff/ANALYSIS-THREEWAY-AND-CLOSED-LOOP-2026-11-29.md`）：
我们反复把"机制能跑"当成"闭环成立"。本脚本只回答四个可机检的问题，
每条都给出**证据路径**，不做主观点评。

    python3 -I scripts/check_closed_loop.py [--records DIR] [--json]

四查：
  ① prompt 携带上一轮 record —— 下一轮 prompt 必须含 record 的字段
  ② KEEP 后卡里有落点 —— 记录为 KEEP 的轮次，必须改到 `_common.py`/`variants.yaml`
  ③ 交付可追溯 —— bench_std.json 必须能指到"谁生成的"或"怎么复跑"
  ④ 自量 vs 引擎同变体差 ≤20% —— 只在**同一变体**上比；变体不同一律判"不可比"

**公共口径（重要）**：③ 不能要求 `detail.generated_by` —— 那是我们引擎写的字段，
A/D 臂没有引擎，按它判会把 8/9 单元误判成失败。可追溯 = `generated_by` **或**
`(impl + command/复跑命令)`。
