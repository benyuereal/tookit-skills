# lang_select - module notes (verbatim from scripts/lang_select.py module docstring)

lang_select —— 这个算子、这个场景，该用什么语言实现。

为什么需要它
------------
`loop.py enumerate` 只给「攻击面」（fusion-boundary / layout-pack 等），
**没有任何东西告诉 agent「用什么语言实现」**。而这个选择影响巨大：

    rmsnorm prefill-8k：lightop(HIP) 197.0µs / tilelang 221.0 / triton 242.0

triton 比厂商慢 23%，但**它在别处又是最优**——`bw_calibrate` 的带宽标定
必须用 Triton 手写 kernel（torch elementwise 只有 1051 GB/s，Triton 能到 1965）。

所以不存在「哪个语言更好」，只存在「哪个算子+哪个场景该用哪个」。

排序规则（三级）
----------------
  1. 有实测的，**按实测时间排**（不许写死顺序）
  2. 无实测但 use_when 命中场景 → 标 unmeasured，排在有实测之后
  3. avoid_when 命中 → 标 excluded，说明为什么排除

纪律
----
语言与攻击面**正交**：语言回答「用什么写」，攻击面回答「改哪里」。
不许把语言塞进 EV —— EV 的四个因子（remaining / 利用率 / 已证伪 / 前提）
全都针对攻击面，「Triton 的 remaining」不存在。
正确用法是两阶段：plan.py 出 surface → lang_select 出 language → (surface, language)。

用法
----
    python3 -I scripts/lang_select.py --card rmsnorm-fused --shape prefill-8k
    python3 -I scripts/lang_select.py --card gemm-fp8 --json
    python3 -I scripts/lang_select.py --selftest
