# op-mqa-logits/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-mqa-logits/_common.py:1

op-mqa-logits 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-mqa-logits/_common.py:29

构造 (q, k, w)。返回 (q, k, w, meta)。

    **K 用 randn 生成后会经过 bf16 舍入** —— 这样 reference 和候选
    吃到的数值完全一致（不是 reference 吃 fp32、候选吃 bf16）。
    

### Plugins/ops/skills/op-mqa-logits/_common.py:56

fp32 参考。

    logits[i,j] = sum_h relu(q[i,h,:] . k[j,:]) * w[i,h]

    **实现要点（都写在 contract 的不变量里）：**
      · relu 在点积之后、乘 W 之前
      · W 是 per-(b,l,h) 的标量
      · fp32 累加

    内存注意：q @ k^T 的中间结果是 [B,L,H,S]，prefill 时会爆内存。
    chunk 参数就是为此 —— 按 L 分块算。
    

### Plugins/ops/skills/op-mqa-logits/_common.py:103

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
