# op-moe-gating-curated/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-moe-gating-curated/_common.py:1

op-moe-gating-curated 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-moe-gating-curated/_common.py:29

构造 gating logits。返回 (gating_output, meta)。

    数值分布按真实 MoE 路由：logits 量级 ~N(0, 1)，这样 softmax 不是均匀分布、
    也不会饱和到 0/1 —— 两种极端都会让 top-k 的 tie-break 与比较分支失真。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:49

fp32 参考：(topk_weights, topk_indices)。

    **不归一化** —— 题面明确要求 topk_weights 是 softmax 原始概率。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:81

预绑定：输出缓冲、入口函数、参数顺序**只在建一次时**决定。

    热路径只剩 `entry(x, w, idx[, False])` 一行。缓冲按 (M, K, dev) 复用 ——
    与改造前一样，**不是**每轮新分配。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:102

形状一律从张量取（E=x.shape[1]），params/kw 只用来兜 TOPK。

    为什么不让 params 必需：ab.py / acc_probe 的通用适配器按 `fn(*inputs)`
    调用（inputs 里只有一个 gating_output），不传 params。要求 params
    会让所有变体在这些通用入口下报 TypeError —— 实测踩过。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:115

aiter 的 topk_softmax（C++ 扩展，非 Triton）。

    签名：aiter.topk_softmax(topk_weights, topk_indices, token_expert_indices,
                             gating_output, need_renorm)
    `need_renorm=False` ⇒ 权重是 softmax 原始概率，与题面语义一致。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:128

torch eager 两步：softmax 一次 launch + topk 一次 launch。

    这是「不用任何库算子」的参照：量出来的是两次 dispatch 的成本。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:156

加载**交付入口** scripts/gating_topk_softmax.py。

    为什么卡的变体要指向交付脚本而不是卡内另写一份：题面要求
    `impl` 字段能让人不看报告就知道跑哪一行代码，而评审会按那条路径复测。
    两边各写一份实现 = 复测的是 A、报告说的是 B。所以这里只做转发。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:184

单 kernel 融合实现 —— 转发到交付入口 scripts/gating_topk_softmax.py。

    输出缓冲按形状复用（每次 torch.empty 要 ~6.6µs，会盖过算子本体）。
    **与 `_skillhub_runner` 同一套 `_prebind`**：两方对等，否则 A/B 比的是包装。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:198

空 kernel：**只量 launch 固定代价**，不算任何东西。

    读 yaml 形状。输出缓冲按形状分配 —— 它存在的唯一目的就是给
    「地板里有多少是 launch」一个实测锚点。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:254

SkillHub(D 臂) 实现 —— **与题面语义完全一致**的基线。

    签名天然对齐：`gating_topk_softmax(gating_output[M,E] fp32, w, idx, renormalize)`
    —— 输入就是 logits，内部 softmax+topk，**不归一化**（renormalize=False，
    与题面「weights 是原始概率」一致）。本卡无需 GEMM，也不需要任何转换。
    

### Plugins/ops/skills/op-moe-gating-curated/_common.py:287

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
