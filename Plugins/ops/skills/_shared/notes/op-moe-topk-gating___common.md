# op-moe-topk-gating/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-topk-gating/_common.py:1

op-moe-topk-gating 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-moe-topk-gating/_common.py:41

稳定 top-k：分数相同时取**较小索引**。

    不直接用 torch.topk —— 它的 tie-break 未在文档中保证，
    跨版本/跨后端可能变。这里显式排序：(-probs, idx) 升序。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:56

fp32 参考：(topk_w, topk_idx)。

    topk_w 是归一化后的权重（和为 1），topk_idx 是离散索引。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:94

SkillHub(D 臂) 的 gate+topk 实现作为**新基线**（2026-11-30 业主指定）。

    语义对齐本卡 reference：`logits = x @ W.T`（fp32）→ softmax → top-K →
    **归一化权重**（D 的原实现在它的任务里不做归一化，这里用 `renormalize=True`）。
    实现本身逐字来自 D 臂 `scripts/gating_final.py`（Triton 单 kernel +
    预绑定 launcher），放 `baselines/skillhub_gating.py`。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:126

同 `skillhub-gating`，但 GEMM 走 **bf16**（fp32 累加），不再每调用
    `x.float()/W.float()` 造两份 fp32 临时张量。

    实测（decode-m32）：fp32 转换+GEMM 65µs、gating kernel 9µs、
    每调用分配临时张量把总时长推到 183µs；bf16 GEMM 只有一次小 GEMM。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:175

W 的 fp32 副本缓存（权重在推理期是常量；按 (id, _version) 失效）。

    为什么安全：torch 的 `_version` 在**原地写**时自增；这里同时存 weakref，
    张量被回收后条目跟着消失，不会把新张量误认成旧的。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:191

SkillHub gating kernel + **缓存权重 fp32 副本** 的 GEMM。

    语义与 reference 完全一致（fp32 GEMM），不做 bf16 舍入 —— 实测 bf16
    输出会让 topk_idx 有 254/256 处不一致（见 refuted: bf16-gemm）。
    省掉的是每次调用都重新 `W.float()` 的那次 2MB 分配与转换。
    

### Plugins/ops/skills/op-moe-topk-gating/_common.py:242

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
