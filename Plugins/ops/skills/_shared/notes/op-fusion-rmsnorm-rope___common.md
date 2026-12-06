# op-fusion-rmsnorm-rope/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:1

op-fusion-rmsnorm-rope 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:32

构造 (q, k, w_q, w_k, cos_sin_cache, positions, meta)。

    cos_sin_cache 按 [max_pos, 2*D] 存：[0:D] 是 cos，[D:2D] 是 sin。
    这样取一行就是全部需要的三角函数值，不用在 kernel 里现算。
    

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:67

interleaved rope：偶数位配 -sin，奇数位配 sin。

    注意 cos/sin 是 [B,S,1,D] 广播到所有头。
    

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:83

fp32 参考：先 rmsnorm（eps 在 sqrt 内）再 rope。

    **刻意不用 torch 的 fused 实现** —— 那是被测对象之一。
    

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:102

lightop 的**厂商融合实现**：rms_rotary_embedding_fuse（单 kernel).

    为什么值得单独一条：这是本机唯一一个真正独立的第三方实现，
    有了它，judge 的 evidence_kind 才能是 vendor_library（而不是自证）。

    口径注意：
      * lightop 要求 cos_sin_cache 与 query 同 dtype（bf16），而参考用 fp32；
      * 它的 cache 布局是 `[cos(D/2) ‖ sin(D/2)]`，我们是 `[cos(D) ‖ sin(D)]`
        （只取偶数位）—— 见 `_lightop_cache()`；
      * 算子**原地修改** query/key，所以进函数前 clone。
    

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:174

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    

### Plugins/ops/skills/op-fusion-rmsnorm-rope/_common.py:147

两趟实现：norm 写出中间态，再读回来做 rope。

            这是**融合要打败的对象**。与 reference 的数学等价，
            区别是把中间态真的写出去再读回来 —— 融合省的正是这一趟。
            
