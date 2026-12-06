# op-roofline/models/attention_decode.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/attention_decode.py:1

attention-decode 的 tile 级模型：给定 decode 形状，算流量、地板与**并行度预测**。

为什么要这个模型
----------------
`templates.py` 的 `attention-decode` 只算流量（bytes / 名义 flops）——
它告诉 agent「这个 decode 该搬多少字节」，但**解释不了达成率差一个数量级**：

    paged-attention-decode（flash_attn，D=128）实测 of_peak 只有 0.03
    mla-absorb            （flash_mla，D=576）实测 of_peak 到 0.35

两者的流量口径几乎一样（都是「1 query 读全 KV」）。差的是**并行度**：
decode 每步只有一个 query，能并行的粒度只有
`batch × heads × ceil(kv_len/block_size) × num_split` 个 KV 块。
块数填不满 CU、或每块太小扛不住固定开销时，DRAM 再空也跑不满。

这个模型因此做三件事：
  1. 流量与内存地板（与 templates 同口径，可交叉校验）
  2. grid = 并行块数，明确它离「饱和」还差多远
  3. 用**饱和经验式**给出 predicted_util

预测公式从哪来（不许拍脑袋）
----------------------------
两组同机实测（BW1100）反推：

  ① auto-iteration/cases/006-mla-decode-absorb/results/mla-decode.json
     mla-absorb，H=32 D=576 block=64
       sweep_batch: B=1 → 0.073, B=8 → 0.259, B=32 → 0.353
       sweep_kv   : KV=2048 → 0.128, 8192 → 0.259, 16384 → 0.312, 32768 → 0.345
  ② auto-iteration/cases/008-paged-decode-ceiling/results/paged-decode.json
     paged (flash_attn)，H=32 D=128 block=64，KV=8192
       sweep_batch: B=1 → 0.006, B=8 → 0.021, B=32 → 0.027, B=64 → 0.029

把 11 个点摊到 (grid, util) 平面上，规律是**干净的**：

    util = U_ceiling(head_dim) × grid_waves / (grid_waves + W0)

  · grid_waves W = grid / CU            —— 并行块数折算成「多少波」
  · W0 = 288                            —— 半饱和波数（W=288 时吃到 U_ceiling 的一半）
  · U_ceiling = min(0.85, 0.031·(head_dim/128)^1.7)

为什么是这两个量、而不是「CU×4 的缺口」分档：
  在 anchor 里连最小的 B=1 也有 grid=4096（=64 波），早已超过 CU×4=256。
  所以「填满 64 CU × 4 波」是**必要不充分**——真正卡住 35% 的是
  「每块 KV 太小、固定开销摊不开」，需要上千波才饱和。W0=288 就是这个尺度。
  本式仍保留 grid < CU（< 64）时的 `low_parallelism` 硬提示（见输出），
  因为那是另一种坏法：CU 都填不满。

为什么 head_dim 进了 U_ceiling：
  D=128 档（paged）饱和后只到 0.029，D=576 档（mla）到 0.35，差 ~12×。
  head_dim 决定单块 KV 的读粒度；但这里它同时**混入了两个 kernel 的实现质量差**
  （paged flash-attn 是已知坏档）。所以 head_dim 是指标不是机制——
  这是本模型最大的不确定项，写进 model_limit。

**这不是物理定律。** 它是从 11 个点反推的经验式。输出必带 `model_limit`
与 `confidence`，别拿它当「预测即事实」。


### Plugins/ops/skills/op-roofline/models/attention_decode.py:141

预测 util（of_peak）。**饱和经验式，依据见文件头。**

    分两段相乘：
      1. 饱和上限 U_ceiling(head_dim) —— 单块读粒度能扛到的最高达成率
      2. 并行填充 fill(W) = W/(W+W0)  —— 当前块数离饱和有多远
    两者独立：块再大，grid 不够也吃不满（B=1 的教训）；
            grid 再多，D=128 的坏 kernel 也上不去（paged 的教训）。
    

### Plugins/ops/skills/op-roofline/models/attention_decode.py:160

返回流量、地板、并行度与预测。**illegal 配置给 reject_reason，不硬算。**

    `warps` 为接口对齐保留（tile 配置的一部分），它只影响占用率，
    本模型不建模占用率——不假装它对预测有贡献。
    
