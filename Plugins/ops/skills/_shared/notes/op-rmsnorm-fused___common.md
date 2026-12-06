# op-rmsnorm-fused/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-rmsnorm-fused/_common.py:1

op-rmsnorm-fused 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-rmsnorm-fused/_common.py:70

fp32 参考：融合残差的 RMSNorm。

    eps 加在 sqrt **内部**（sqrt(mean+eps)）——这与主流实现一致，
    且是 contract.yaml 的 eps_position 不变量要求的。
    

### Plugins/ops/skills/op-rmsnorm-fused/_common.py:181

寄存器驻留的融合残差 RMSNorm（手写 HIP，比 lightop 快 10.6%）。

    配置固定为 t64-VEC8（四组 sweep 里最快那组，同批 base 0.2019ms）。
    H 必须 = 64*8*8 = 4096；换形状要重新生成 kernel。
    

### Plugins/ops/skills/op-rmsnorm-fused/_common.py:217

lightop 的 fused_add_rms_norm：**原地改写 x 与 residual**。

    实测 2026-11-23（prefill-8k, M=8192 H=4096 bf16, events 隔离, 30 次中位）：
      203.1 µs / 991 GB/s / util 0.575（3 遍 = 201 MB）
    对照我方 fused-3pass-triton：172.5 µs ⇒ 我方快 1.18x（同口径纯 kernel）。

    原地改写的后果：**同一个 buffer 连跑会累积错误**（x 被写成 output，
    下一轮读到的输入已经变了）。调用方必须每轮喂副本，ab.py/run_isolated 已处理。
    

### Plugins/ops/skills/op-rmsnorm-fused/_common.py:259

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
