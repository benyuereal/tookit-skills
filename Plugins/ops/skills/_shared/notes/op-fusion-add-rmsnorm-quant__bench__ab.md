# op-fusion-add-rmsnorm-quant/bench/ab.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-fusion-add-rmsnorm-quant/bench/ab.py:3

op-fusion-add-rmsnorm-quant 的 A/B 适配器 —— **薄适配**：通用实现在 `skills/_shared/bench_ab.py`。

为什么薄：19 张卡的 `bench/ab.py` 曾各抄一份 150~260 行的计时循环，口径漂移过一次
（iters 取 rounds*7、没有 event_batched、base 不每轮重测）。现在协议只有一份：
event_isolated / event_batched / end_to_end 可 claim，back_to_back 只筛方向；
rounds 下限 3；base 每轮重测；真实迭代数写进 caliber.iters。

契约见 `engine/loop.py` 的 ADAPTER_AB。

