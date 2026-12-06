# op-fused-add-rmsnorm/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-fused-add-rmsnorm/_common.py:1

op-fused-add-rmsnorm 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-fused-add-rmsnorm/_common.py:62

fp32 参考：残差先加，再在 sqrt 内加 eps。

    与 lightop.RMSNormAdd 的口径一致——这是 contract.yaml 的
    eps_position / residual_semantics 两条不变量要求的。
    

### Plugins/ops/skills/op-fused-add-rmsnorm/_common.py:155

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
