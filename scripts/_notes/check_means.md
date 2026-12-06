# check_means - module notes (verbatim from scripts/tools/check_means.py module docstring)

check_means —— 手工候选必须先写清算理，再开跑。

为什么需要它（借 v7.1 的「先写推理再跑」）
----------------------------------------
本仓现有闸门只看 `expect` 在不在、是不是数（check_expect.py）。结果是
「先跑再看」：候选写个 -8% 就能进队列，为什么这么改、预期卡在哪，全空。
研发与搜索的差别就在这里 —— 前者说得出机制和预期瓶颈，后者只是试。

但**不能照搬**：`advance --forge` 会程序化生成变体（scripts/advance.py
写 overlay，Plugins/ops/engine/loop.py 打 `_origin: advance-overlay`），
它们没有人类推理可写。所以规则只分两支：
  · 手工候选（无 _origin）→ 必须写齐 means / predicted_effect / expected_bottleneck
  · 自动生成候选（_origin: advance-overlay）→ 免检，但必须有 forge_evidence，
    证明它真过了编译体检；否则无法区分「真生成」和「手填冒充」。

判据（只有两条，别加第三条）
----------------------------
1. means：非空、去空白后 ≥15 字符、不是 TODO/待定/略 这类占位符。
   ≥15 是防「优化一下」「调参」—— 那种话等于没写，跑出来也无法归因。
2. predicted_effect：必须能被机器解析（-6%~-10% / -8% / 0%）。散文预期
   无法证伪：「省一次写回」涨了 3% 算不算兑现？没人说得清（check_expect 的教训）。
   数值端点复用 check_expect.NUMERIC，不另起一套正则，否则两处会漂移。
3. expected_bottleneck：断言预期卡在带宽/算力/发射/延迟/混合。取值必须是
   surfaces.yaml 里出现过的 class，或词表里的 bound 词。自造词（"gpu-bound"）
   无法与 loop.py 的天花板约束对齐，写下来也没人会读。

边界与语义
----------
纯函数式：路径进、问题列表出；不写文件、不改 YAML、不碰 GPU。只查 pending
（已 adopted/verified 的候选已经跑完，回头补 means 不是这道闸门的事）。
退出码：0 全过 / 1 有违规 / 2 用法错误或找不到文件。

用法
----
    python3 -I scripts/check_means.py Plugins/ops/skills/op-rmsnorm-fused
    python3 -I scripts/check_means.py <卡> --json
    python3 -I scripts/check_means.py --selftest
