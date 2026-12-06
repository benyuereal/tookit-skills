# op-roofline/models/matmul.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/matmul.py:1

matmul 的 tile 级模型：给定 (M,N,K) 与 tile 配置，算资源、地板、预测。

为什么要这个模型
----------------
`templates.py` 的 matmul 模板是**流量级**——只算 bytes/flops，不碰 tile。
所以 agent 知道「这个 GEMM 该达到 3941 µs」，但**不知道怎么调 tile 才能达到**。

本模型补 tile 那一层：BM/BN/BK/warps/stages → LDS / VGPR / CTA/CU / 预测 MFU。

预测 MFU 的公式从哪来（不许拍脑袋）
-----------------------------------
三个实测点，来自 hbird-gemm 的同机实测（/workspace/hbird-gemm/docs/DESIGN.md）
与 hbird Phase 9 的 ladder：

  ① 纯 mmac issue floor         1.6017 ms = 686.5 TF   （无内存/无等待/无 barrier）
  ② 我们最好的结构 256×256×64          1.6708 ms = 658.1 TF（上述 floor 的 96%）
  ③ hipBLASLt 同形状                   1.8931 ms = 581 TF  （82-85% of floor）

三个点给出的规律：
  - **ISA 上限是 686.5 TF**（16×16×32 fp8 mmac，无更宽的指令）
  - 达到 ISA 上限 96% 需要「C store 被隐藏 + A 读不阻塞 + barrier 摊薄」
  - 只有 76-77%（我们的结构）到 82-85%（hipBLASLt）是**常规 tile 能到的区间**

所以预测 MFU 不能简单按 tile 大小插值——**tile 只决定两件事**：
  1. 能不能装下（LDS/VGPR 上限）→ 不能就 illegal
  2. 驻留 CTA/CU 够不够（决定延迟隐藏）
至于「装得下且驻留够」之后能到多少，取决于实现质量，tile 已经解释不了。

本模型因此分两段：
  legal 判定  → 硬约束（LDS <= 64KB, VGPR <= 255, grid >= 64）
  预测 MFU    → 用**分段经验式**，每段标注依据，并给 confidence

**这不是物理定律。** 它是从 3 个实测点推的经验式，只在 bf16/fp8 大 GEMM 上验证过。
输出必带 `model_limit`，别拿它当「预测即事实」。


### Plugins/ops/skills/op-roofline/models/matmul.py:75

bm 决定累加器（影响 VGPR）；lds_rows 决定 LDS 占用（A 子块高度）。

    **这两个必须分开**：hbird 的 256×256 tile 用 32 行子块搬 A，
    LDS 只占 32*64*2*2=8KB，但**累加器仍是 256×256/512=128 VGPR**。
    第一版把整块 bm 传进 LDS 公式，算出 64KB，把 LDS 腿压到 1 CTA/CU ——
    比真实值严了 4 倍。
    

### Plugins/ops/skills/op-roofline/models/matmul.py:148

预测 MFU。**分段经验式，每段有依据，不是拟合出来的黑箱。**

    逻辑链（三个实测点支撑）：
      1. 驻留 CTA/CU == 0          → 根本跑不了
      2. 驻留少（<=1）且 grid 刚够  → 延迟藏不住，落在 UTIL_FLOOR ~ 0.65
      3. 驻留 >=2 且 tile 够大     → 常规已调优实现区间，UTIL_TYPICAL 附近
      4. tile 极大（>=256×256）    → 才有机会摸到 UTIL_CEILING

    **局限**：tile 之外的因素（epilogue 是否隐藏、A 读是否阻塞、barrier 摊薄）
    本式完全没建模。hbird 实测同样 256×256 的 tile，光把 C store 隐藏
    就从 522 TF 涨到 552 TF（+5.7%）。所以本式只能给量级，不能给精确值。
    

### Plugins/ops/skills/op-roofline/models/matmul.py:191

lds_sub_rows：A 的子块高度。给 None 按整块 bm（保守上界）；
    给实际值（如 hbird 的 32）则算出更贴近真实的 LDS。
