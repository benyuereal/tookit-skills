# op-roofline/models/mqa_logits.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/models/mqa_logits.py:1

mqa_logits（DSA indexer 打分）的机器模型。

公式：logits[i,j] = Σ_h max(0, Q[i,h,:]·K[j,:]) · W[i,h]
  Q: [S, H, D]   K: [SKV, D]   W: [S, H]   D = indexer 头维（通常 128）

**算术强度只能按「kernel 实际实现的复用」算，不能按理论上限算。**
本文件初版在这里错过一次，方向完全反掉（2026-10-27 实测更正，见 kb/op-opt/mqa-logits-model-20261027.md §〇）：
初版假设「K 被同一 q-block 的全部 BM 行复用」，而真实 decode 内核的 grid 是
「一个 KV 块 × 一个 batch」——BM 行之间的复用**根本没有被实现**，next_n 也没并进 N 维。

所以模型只有一个核心变量 `q_per_ktile`：
    **多少条 query 共享同一份被流式读过的 K**
    ⇒ K 被整份读 `p = ceil(S / q_per_ktile)` 遍
    ⇒ AI = 2·q_per_ktile·H / kv_bytes

    q_per_ktile=1     ⇒ AI = 2H/bytes   （H=32/fp8 ⇒ 64 FLOP/B ⇒ **访存受限**）
        = 现成 decode 内核：只把 heads 并进 GEMM 的 N 维，query 之间不复用。
    q_per_ktile=next_n ⇒ AI 提高 next_n 倍（把 next_n 并进 N 维）
    q_per_ktile=BM    ⇒ AI = 2·BM·H/bytes（真 GEMM 把 BM 行 query 和 heads 一起当 N 维）
        = prefill 的正常 tile 形状 ⇒ 8192 FLOP/B ⇒ **算力受限**

机器平衡点 = peak_tf/bw。fp8 achievable 579.7e12（constants.yaml:fp8_peak_layers）
除以带宽实测（bw_calibrate：add 1634 GB/s 为观测最高）≈ 355 FLOP/B。
通量分母用 bw-ladder 实测（纯读 1965 / 2:1 档 1730）。历史值 1724 已作废。

推论（可直接指导设计，不必试）：
  1. **decode 是访存受限**，杠杆是「把 next_n / 跨 query 的复用并进 GEMM 的 N 维」= 重构数据流，
     不是调 tile 参数、不是提高 MMA 利用率。生产 fold 路径
     （`_deepgemm_fp8_paged_mqa_logits_nextn_fold`）做的正是这件事。
  2. **prefill 是算力受限**（q_per_ktile 大）。两档杠杆完全不同，报告里必须写档位。
  3. logits 输出 [S, SKV] **比 K 本身还大**（fp32：S·SKV·4 vs SKV·D·1）。设计上必须融合 topk。

**警告**：`peak_tf=540` 是在 K 很大的 dense GEMM 上标定的，本算子 K=D=128（fp8 16x16x32 只有 4 步），
该形状的实际峰值**未标定**。达成率的分子可信、分母不可信，引用时必须带这句。


### Plugins/ops/skills/op-roofline/models/mqa_logits.py:64

从设备查询 CU 数；读不到时退回 constants.yaml 的实测值并打印来源。

    为什么不再写死 69：原值来自 hy-smi 逐卡读数（69/70/71），与 torch /
    hbird-gemm README / dmesg SE 位图的 64 不符，会让按 CU 归一的量偏 ~8%。
    

### Plugins/ops/skills/op-roofline/models/mqa_logits.py:88

返回各吞吐地板与算术强度。时间单位 µs。

    `q_per_ktile` 是本模型唯一的复用参数，**必须按 kernel 实际实现填**：
      - 现成 decode 内核 → 1（只用 heads 做 N，query 不复用）
      - 生产 fold 路径   → 用 `next_n=N, fold_nextn=True` 表达，等价于 q_per_ktile=N
      - 标准 prefill tile → BM（默认 128）

    不传 `q_per_ktile` 而传 `fold_nextn=True` 时，自动取 next_n。
    
