// moe 算子 HIP 实现 —— **编译通过的骨架**（kernel 逻辑由 agent 实现，2026-12-05 强制 HIP 通道）
//
// 契约（与 _common.py / candidates.yaml 对齐）：
//   int moe_forward(const void* x, const void* gate_w, const void* w1,
//                   const void* w3, const void* w2, void* y,
//                   int M, int H, int I, cudaStream_t stream)
// 返回 0 = 成功；非 0 = 失败（引擎会判 impl-broken，不消耗方向预算）。
//
// **结构参照**（不要写朴素版）：baselines/impl.py 的 CFG 与
//   baselines/kernels.py 的四段 Triton kernel（gate_route / gemm1_swiglu /
//   gemm2 / combine）。1:1 移植 grouped + BM128xBN128xBK64 + LDS 双缓冲 +
//   SwiGLU 融合 + mfma/MMA，再按 derive_hip_plan 推的参数优化。
//   目标：2 CTA/CU 驻留（VGPR <= 64/线程）；交付门槛 <=1.5x base。
#include <hip/hip_runtime.h>

extern "C" int moe_forward(const void* x, const void* gate_w,
                           const void* w1, const void* w3, const void* w2,
                           void* y, int M, int H, int I,
                           hipStream_t stream) {
    (void)x; (void)gate_w; (void)w1; (void)w3; (void)w2;
    (void)y; (void)M; (void)H; (void)I; (void)stream;
    // TODO(agent): 实现真的 kernel；当前返回失败让引擎判 impl-broken
    return -1;
}
