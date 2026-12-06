# check_expect - module notes (verbatim from scripts/tools/check_expect.py module docstring)

check_expect —— 候选的 expect 必须是数值。

为什么需要它（2026-11-24 实测发现）
----------------------------------
`calibrate.py` 要算「预测 vs 实际」的比值，前提是 `expect` 能解析成数。
但真实数据里 op-rmsnorm-fused 的三条 expect 全是散文：

    "triton 融合 vs lightop 融合（同语义 2读2写）"
    "inplace=True 时省一份残差写回"
    "hidden 非 2 的幂时向量化宽度受限造成的损失"

结果 **7 条记录 0 条可校准** —— EV 的事前校准根本用不了。

散文 expect 还有一个更深的毛病：**它无法被证伪**。
"能省一次写回" 涨了 3% 算不算兑现？没人说得清。写 `-11%` 就能。

判据
----
`expect` 必须是 `-?\d+(\.\d+)?%` 或 `\d+(\.\d+)?x`。
没有数值的必须在 `expect_basis` 里写明为什么（通常是"未实测"），
且 `expect_confidence` 标 low。

用法
----
    python3 -I scripts/check_expect.py --all
    python3 -I scripts/check_expect.py --skill Plugins/ops/skills/op-rmsnorm-fused
    python3 -I scripts/check_expect.py --selftest
