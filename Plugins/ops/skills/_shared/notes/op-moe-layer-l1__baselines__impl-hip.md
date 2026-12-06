# op-moe-layer-l1/baselines/impl-hip.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-layer-l1/baselines/impl-hip.py:1

impl-hip: impl-q + 手写 HIP combine kernel（替换 Triton _combine）。

combine 段：y[m,n] = sum_k c3[m*TOPK+k, n]（fp32 累加，输出 bf16），
并把路由计数器 counts 清零。HIP kernel 直接跑在 HIP 上，不经 Triton codegen。

