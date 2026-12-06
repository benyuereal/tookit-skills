# op-moe-align-permute/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-align-permute/_common.py:1

op-moe-align-permute 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-moe-align-permute/_common.py:31

构造 (x, topk_idx)。返回 (x, topk_idx, meta)。

    topk_idx 每行选 K 个**互不相同**的专家（模拟真实路由）。
    

### Plugins/ops/skills/op-moe-align-permute/_common.py:48

按专家分桶 + 计算每个 (token, k) 的目标槽位。

    pad=True （默认）：每个专家块按 align 向上取整，返回 padded 布局
                        （`moe_align_block_size` 的语义）。搬运量 = sum(ceil(count/align)*align)。
    pad=False        ：不补零，总行数恰为 M*K（`groupgemm_permute` 的语义）。

    **两种口径必须分开比**：实测 M=8192 K=8 align=128 时，
    padded=73344 行 vs unpadded=65536 行，差 11.9% 的搬运量。
    拿 padded 的实现比 unpadded 的对手，就是比两件不同的活。

    返回 (slot_map[M, K], block_start[E], counts[E])。
    

### Plugins/ops/skills/op-moe-align-permute/_common.py:81

参考实现：返回 (permuted, slot_map)。

    permuted 的形状是 [total_slots, H]，pad=True 时空槽位填 0（哨兵）。
    slot_map 是 [M, K]，给出每个 (token, k) 落到哪一行。

    pad=False 时 total_slots == M*K，与 `lightop.groupgemm_permute` 等语义。
    

### Plugins/ops/skills/op-moe-align-permute/_common.py:154

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
