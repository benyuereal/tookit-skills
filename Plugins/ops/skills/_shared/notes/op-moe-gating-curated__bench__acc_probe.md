# op-moe-gating-curated/bench/acc_probe.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-gating-curated/bench/acc_probe.py:3

op-moe-gating-curated 的精度适配器 —— **薄适配**：通用实现在 `skills/_shared/acc_probe.py`。

ADAPTER_ACC 契约（qscale 结构 + ULP 判据 + 多输出取最差）只有一份。
文件不存在时 loop.py 的精度检查会被**静默跳过**（acc_ok 恒 False），所以保留本入口。

