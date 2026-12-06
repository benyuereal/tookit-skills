# op-roofline/models/sparse_mla.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/sparse_mla.py:1

稀疏 MLA 前向的机器模型：给定设计 → 各吞吐地板 + 绑定约束。

不预测绝对耗时（那需要把依赖链也建模），只回答**哪个上限先到顶**。
这个回答足以决定「下一刀往哪切」，而且不会被拟合噪声污染。

关键量全部来自可数的东西：
  MMAs      = CTAs × blocks × [(bm/16)(bi/16)(d/16) × 2]      # QK 与 PV 条数相同
  读取字节  = CTAs × blocks × bi × d × 2B                     # 每 CTA 各自 gather
  CTA 轮数  = ceil(CTAs / (CU × CTA每CU))

三个地板：
  内存地板 = 字节 / 实测流式峰值带宽
  算力地板 = MMAs / (31.6 条/cycle × 时钟)
  并发上限 = 每 CU 驻留 CTA 数 × CU 数 × 每 CTA 的 wave 数（决定能有多少个独立依赖链同时在飞）


### Plugins/ops/skills/op-roofline/models/sparse_mla.py:51

从设备查询 CU 数；读不到时退回 constants.yaml 的实测值并打印来源。

    为什么不再写死 69：原值 69 来自 hy-smi 的逐卡读数（69/70/71），与
    torch / hbird-gemm README / dmesg SE 位图三方给出的 64 不符，会让所有
    按 CU 归一的量（per-CU 摊销、rounds、waves_per_cu、MFMA/CU）偏 ~8%。
    详见 constants.yaml:compute.cu_count 的更正记录。
    
