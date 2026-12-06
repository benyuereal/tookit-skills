# _shared/bench_ab.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/_shared/bench_ab.py:1

通用 A/B 适配器实现 —— 19 张卡的 `bench/ab.py` 只留 CLI shim，逻辑全在这里。

契约见 `engine/loop.py` 的 ADAPTER_AB：输出
    {"shape": {...}, "runs": [{"base_ms", "base_mad", "variants": [...]}]}

口径（不可 claim 的教训都在注释里）：
  * 可 claim 的测量模式 = event_isolated / event_batched / end_to_end；
    back_to_back 只筛方向（kernel 间会重叠，偏乐观）。
  * base 每轮重测；rounds 下限 3；event_batched 固定 50 iters、flush 在
    event 对之外、循环内不 sync、末尾一次 synchronize（DISPATCH-20 §2）。
  * 真实迭代数写进 caliber.iters —— 不写的话 bench_std.iters 会退回 rounds，
    答不出「这个中位数是几次的中位」（2026-12-02 实测 24 条记录 iters 全缺）。

