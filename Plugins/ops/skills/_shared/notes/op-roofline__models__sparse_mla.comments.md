# op-roofline/models/sparse_mla.py 的注释段（迁出 .py，COMP-SKILLS）

### line 5

# ---- 机器常数单源（P2-D，2026-12-06）：CU 数 / VGPR·LDS 预算 / wave 宽度 只在

### line 6

# `Plugins/ops/engine/constants.py` 定义（它从 op-roofline/constants.yaml、

### line 7

# op-atlas/bw-ladder.yaml、op-hip-compile/inspect_so.py 读权威值）。

### line 8

# models/ 以文件路径被 derive.py 加载（不是包），所以按路径把 engine/ 挂上

### line 9

# sys.path 后按仓库约定导入；本文件不再写第二份字面量。

### line 26

# derive.py 的动态分发契约。

### line 49

# 历史（同一天改了两次，都值得记）：

### line 50

#   19.7 ← 由「2048^3 实测 217 TF = 88% 峰值」反推，小形状不能当峰值

### line 51

#   31.6 ← 由单轮采样的偶发高值 310 TF 反解，多轮采样后实际是 279

### line 52

#   25.2 ← 279 TF / (8192 × 1350 MHz)。与 fp8 标称 560 的 2:1 关系自洽（279/280=99.7%）

### line 54

# 每 CU 的 VGPR / LDS 预算与 wave 宽度全部来自 engine/constants.py 单源：

### line 55

# · VF_LIMIT = 768-VGPR 模式（4 SIMD × 64 lane × 768 = 196608）——本项目所有

### line 56

#   kernel 都用 `-mllvm=-support-768-vgprs=true` 编译；未开该 flag 时才是

### line 57

#   65536（VGPR_BUDGET_NON_768）。

### line 58

# · LDS_PER_CU = 64 KB；WAVE = 64。

### line 59

# 交叉验证（2026-11-13）：hbird-gemm prefill kernel 172 VGPR × 512 线程实测

### line 60

# 2 CTA/CU，只有 196608 能复现（65536 会算出 0）；本仓库的 LDS 探针

### line 61

# （28672→40960 强制 1 CTA）实测 +68%，也与「基线是 2 CTA/CU」一致。

### line 76

# --- FLOP 总量：与切分方式无关 ---------------------------------------

### line 77

# QK^T 是 [S,H]×[d] × [d]×[topk]，PV 是 [topk]×[S] × [topk]×[d]，各一遍。

### line 78

# 所以 FLOP = 4 × S × H × topk × d，**不含 bm、不含 replicate_h、不含 split**。

### line 79

#

### line 80

# 旧写法 mmas = ctas*blocks*(bm/16)(bi/16)(d/16)*2 代数上等于

### line 81

#   FLOP = 4 × S × replicate_h × bm × d × topk

### line 82

# 只有 replicate_h × bm == H 时才等于真值。默认 replicate_h 是按 H 分桶拍的，

### line 83

# 于是 H=32/bm=32 时高估 4×、H=128 时低估 2× —— 算力地板跟着错同样倍数，

### line 84

# 足以翻转 cost_bound。我们的形状恰好 H=64/bm=32/rep=2 命中，属侥幸（D2）。

### line 90

# split-K 的额外代价：每段结局要写出 partial（m, l, acc），再一次性 combine。

### line 91

# 每个 CTA 的累加器是 [bm, d] fp32，写一遍再读一遍 ⇒ ctas × bm × d × 4B × 2。

### line 92

# 只在 split>1 时计入，且**不摊进 mem_us/mma_us** —— 它是并行度换来的固定开销。

### line 99

# --- LDS 预算（R6）------------------------------------------------------

### line 100

# 从生成 HIP 的 buf_dyn_shmem 偏移反出的结构式：

### line 101

#   3 份 KV 列分片（每片列宽固定 d/4=128；第 4 片与别的 buffer 别名复用）

### line 102

#   + 1 份 S 打分缓冲 [bm, bi] fp32

### line 103

# 注意：列分片宽是 d//4（kernel 结构决定），与 num_split（序列维切分）无关。

### line 104

# 校准：bm32/bi32 = 28672 B、bm64/bi32 = 32768 B，与生成代码逐个偏移完全一致。

### line 108

# 片上预算：按线程上限 256 VGPR 估（下界；真实值看 tools/hipbudget.py 再查编译产物）

### line 109

# 整数下取整：驻留 CTA 数只能是整数，2.28 要报 2（2026-11-13 修正，之前显示 2.3 误导）

### line 117

# 每 CTA 的串行长度：blocks 个「QK → 归约 → softmax → PV」链，split 后除以 split

### line 120

# 摊到「每 CU 每块」的口径：总时间 × CU / 总块数 = 该 CU 处理一块要多久。

### line 121

# 这个口径下内存地板与算力地板可以直接相加/取大，做重叠分析。

### line 131

# 本模型的回答就是「哪个上限先到顶」，所以 bound 必须由两个地板**算**出来，

### line 132

# 不能只写在 MODEL_SPEC 里当常量。derive.py 的 emit_json 读 r["bound"]

### line 133

# 决定 roofline.json 的 cost_bound/binding；漏这个键会让 cost_bound=None，

### line 134

# 下游 floor/propose/loop 的 bound 门全部判「缺 bound」。

### line 135

# 实测 2026-12-03：漏键 → cost_bound=None → explore 的 roof 无绑定结论。

### line 189

# 一个 CTA 都装不下第二个 ⇒ 没有任何可切换对象来填这段等待（R3）

