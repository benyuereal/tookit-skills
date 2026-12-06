# op-roofline/models/reduce_lastdim.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/reduce_lastdim.py:1

reduce-lastdim 的 tile 级模型：行内归约实现决定同样流量能跑多快。

为什么要这个模型
----------------
`templates.py` 的 `reduce-lastdim` 是**流量级**——只算 bytes（2读2写 = 268.4 MB），
不碰「行内归约怎么做」。于是 agent 知道「这个 rmsnorm 该搬 268.4 MB」，
但**不知道换成哪种归约实现、换多少 vec_width 才能跑满**。

本模型补归约那一层：block_rows / warps / vec_width / reduce_impl
→ LDS / 归约深度 / 预测 util。

预测 util 的公式从哪来（不许拍脑袋）
-----------------------------------
三个实测点，同一形状（M=8192, H=4096, bf16, 2读2写 = 268435456 B），
同一台机器、同一轮 interleaved 测量（op-rmsnorm-fused/results/impl-ranking.json
+ ledger.md 2026-11-24 复核）：

  ① lightop（厂商 HIP）  197.0 µs  达成率 0.811
  ② tilelang             221.0 µs  达成率 0.723
  ③ triton               242.0 µs  达成率 0.660

达成率分母 = 268435456 B / 1680 GB/s = 159.78 µs（1:1 档 achievable BW）。

三个点给出的规律：
  - **流量完全相同**，差 23% 全在归约实现：
      HIP 能手写 `__shfl_down_sync` / `ds_bpermute`，归约全在寄存器（LDS=0）；
      tilelang 能部分控制，编译器仍会插 LDS；
      triton 无法控制归约方式，编译器决定，通常走 LDS 树归约。
  - **H 越大，归约深度越大**，实现之间的差距越明显；H 小则被固定开销摊薄。
  - vec_width 决定每次访存搬多少，2→4 能减少访存指令数、提升有效带宽。

所以预测 util 不能按 bytes 插值——**bytes 三者一样**。它按 reduce_impl 分档，
每档一个实测锚点，再用 H / vec_width / warps / block_rows 做小幅修正
（修正在锚点形状处严格为 1.0，保证回测等于实测）。

**这不是物理定律。** 它是从 3 个实测点 + 归约机制推的经验式，只在一个形状上验证过。
输出必带 `model_limit`，别拿它当「预测即事实」。


### Plugins/ops/skills/op-roofline/models/reduce_lastdim.py:103

归约深度 = 线程内串行步 + 跨 lane 步 + 跨 warp 步。

    ceil(log2(H / threads))  行内元素分到每个线程后，线程内还要串行累加几步
    ceil(log2(warps))        跨 warp（每 warp 64 lane）的树深
    '跨 lane 的 log2(64)=6' 被吸收进第一项的分母，不单独列。
    

### Plugins/ops/skills/op-roofline/models/reduce_lastdim.py:117

资源用量。**归约方式的差别就体现在 LDS 上**：
      shfl  → LDS = 0（全在寄存器里换）
      lds   → 每行 H 个 fp32 中间量落到 LDS：block_rows × H × 4 B
               （fp32 是因为归约/平方和必须 32 位精度，不随 dtype_bytes 变）
    

### Plugins/ops/skills/op-roofline/models/reduce_lastdim.py:173

预测达成率。**按 reduce_impl 分档，每档一个实测锚点 + 小幅修正。**

    修正因子在锚点形状（H=4096, warps=4, vec=2, block_rows=1）严格为 1.0，
    所以回测 M=8192 H=4096 时输出就是 0.811 / 0.723 / 0.660。

    修正的三条机制（各自有依据，不是拟合）：
      1. H 越大，行内归约占 kernel 时间的比例越大 → 实现差距放大；
         小 H 被固定开销摊薄，有效带宽略低。
      2. warps 越多，跨 warp 树浅、并发高，但同步开销也大 → 小幅变化。
      3. vec_width 越大，访存指令越少、有效带宽越高，到 4（dwordx4）封顶。
      4. block_rows 只对走 LDS 的实现加惩罚（LDS 占用与行数成正比）；
         shfl 实现每行独立，block_rows 不改变归约成本。
    

### Plugins/ops/skills/op-roofline/models/reduce_lastdim.py:218

返回资源、地板、预测。**illegal 配置给 reject_reason，不硬算。**

    outputs: 2 = 1读1写（默认，rmsnorm/layernorm）；4 = 2读2写（含 residual_out）。
    
