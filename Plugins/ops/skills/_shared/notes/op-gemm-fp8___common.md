# op-gemm-fp8/_common.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-gemm-fp8/_common.py:1

op-gemm-fp8 卡的薄 adapter（COMP-SKILLS 公共化）。

本卡非活跃：变体实现已归档，只保留 build_inputs / reference / load_shape / ref-heavy。完整历史实现见 updates/archive/skills-2026-12-06/。

### Plugins/ops/skills/op-gemm-fp8/_common.py:32

构造 fp8 GEMM 输入。返回 (A, B, meta)。

    重量级 fp8 模拟：按 e4m3 量化再反量化回 bf16，与真实 kernel 吃到的数值一致。
    标度用 per-tensor。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:53

fp32 稠密参考。

    **刻意用 torch.mm 而不是 _scaled_mm**：后者是被测对象之一，
    拿它当 oracle 会掩盖它的误差。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:67

TileLang AMD MatrixCorePreshuffle 的 fp8 GEMM（kernels/ 里的实现）。

    签名：`build(M, N, K)` → JIT kernel，调用是 `kern(A[M,K], Bt[N,K]) -> C[M,N] bf16`。
    注意 B 要 **[N, K]** —— 本卡 build_inputs 给的是 [K, N]，转置按 data_ptr 缓存。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:95

按「源张量对象 + 形状」缓存 B 的转置副本。

    **不能只用 data_ptr**：前一个形状的 B 被释放后，分配器会把同一地址交给
    下一个形状的 B，于是转置副本是旧数据的（2026-12-01 实测：decode-m32 之后
    再跑 prefill-8k，preshuffle 的 cos 掉到 4e-5，而单独跑又正常）。
    用 weakref 绑住源对象：它一被回收，缓存就失效。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:114

lightop 的 hipBLASLt channelwise w8a8 GEMM（`_kme` 后缀必需）。

    实测契约（2026-12-01）：A[M,K] e4m3、B 必须 **[N,K]**、C 返回 bf16；
    scale_a/scale_b 要**列向量** [M,1]/[N,1] fp32（传 [M] 会广播错维度）；
    没有 `_kme` 的那条报 ValueError: Unsupported input dtype。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:149

DeepGEMM 的 gfx938 fp8_e4m3 NT GEMM（`deepgemm.fp8_gemm`）。

    实测本机 2026-12-01：4096³ 0.266 ms = 517 TF、8192x4096x4096 0.525 ms = 524 TF，
    对 fp32 参考 max_abs=7.8e-3、cos=1.0、5 次重复逐位一致。

    API 契约：a=(A[M,K], scale_a[M] f32)、b=(B[N,K], scale_b[N] f32)、d[M,N] bf16。
    题面无 scale ⇒ 传全 1 向量（乘 1 精确）。B 必须 [N,K]：本卡 build_inputs 给
    [K,N]，转置按源张量缓存（入口布局是硬要求，不该每轮重付）。
    输出缓冲按形状预分配并复用 —— caliber 写 alloc=False（kernel-only）。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:199

hbird-gemm 的 fp8 GEMM（我们自己的最强实现，作 competitor 基线）。

    契约（plugins/hbird_ops.py::_check_operands）：A[M,K] e4m3、B**[N,K]** e4m3、
    C[M,N] bf16，scale_a[M]/scale_b[N] fp32。本卡 build_inputs 给的是 B[K,N]，
    转置按 data_ptr 缓存（布局是入口的硬要求，不该每轮重付）。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:227

aiter 的 gfx938 opus fp8 GEMM。

    实测 2026-11-23：aiter fp8 47.8 TF vs aiter bf16 24.6 TF（同库同形状）⇒ 1.94x。
    **这条比值证明是原生 fp8 MMA，不是 dequant 回退** —— 若走回退两边都跑 bf16 MMA，
    比值应 ≈1.0。判「是否原生 fp8」必须同库同形状对照，跨库比会得出错误结论。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:250

手写 HIP fp8 GEMM。**当前是朴素 tiled 实现，不是优化版。**

    存在的理由：另外三个变体（tilelang / tilelang-rs / hand-hip 本身）
    的 adapter 都是空的，只有 aiter 能跑，凑不成 A/B 对比，
    导致 B（对比）和 R（轮次）两项无法推进。

    先有一个能跑、能对数的实现，才能谈优化。当前这个必然比 aiter 慢，
    这是预期的 —— 它的价值是给出「朴素实现到厂商库差多少」这个基线。
    

### Plugins/ops/skills/op-gemm-fp8/_common.py:305

本卡非活跃：变体实现代码已归档到 updates/archive/skills-2026-12-06/。

    只保留 ref-heavy（fp32 参考）以支持正确性门与 bootstrap 冒烟；
    要复活某个变体，把对应实现从归档区取回并在这里加回分支。
    
