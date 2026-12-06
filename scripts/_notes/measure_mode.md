# measure_mode - module notes (verbatim from scripts/tools/measure_mode.py module docstring)

measure_mode —— 测量模式的单一真源。**它决定一个结论能不能被 claim。**

为什么这个文件存在
------------------
R0 跑出的第一条记录说 `fused-3pass-triton` 比 `lightop-fused` **快 17.4%**。
同一形状、同一对实现，`ledger.md`（event 隔离）记的是**慢 6.7%**。**符号相反。**

根因不是测量误差，是结构缺口：`bench/ab.py` 用的是 `back_to_back`
（无 per-iter sync），自己写着「偏乐观约 23%」，而 `loop.py` 写记录时
**这个字段一个字都没进 record**（实测 `grep -c measure_mode loop.py` = 0）。

更严重的是：那个「23%」本身也是错的。实测两个实现的乐观度分别是
1.506 / 1.166（`k₁/k₂ = 1.292`）——**偏差逐实现变化，不存在任何可移植的修正因子**。
所以只有一条路：同模式才能比，且 back_to_back 永远不可 claim。

与 judge() 的关系（关键）
------------------------
`judge()` 只能判**噪声**（MAD），判不了**偏差**（bias）。
实测证据：
    R0 背靠背   : Δ/(3×MAD) = 79 倍   ← 看似极度显著，符号是反的
    ledger 隔离 : Δ/(3×MAD) = 1.01 倍 ← 只勉强过线，符号是对的
符号错的口径「显著性」高 78 倍，因为 back_to_back 的 MAD 极小（它测理想流水），
而偏差是系统性的、被极小的 MAD 完全掩盖。

⇒ **measure_mode 必须是独立前置门，不能折进显著性检验。**

用法
----
    from measure_mode import MODES, claimable, same_mode
    python3 -I scripts/measure_mode.py --selftest
