// moe 算子 HIP 实现 —— **编译通过的骨架**（kernel 逻辑由 agent 实现，2026-12-05 强制 HIP 通道）
//
// 契约（与 _common.py / candidates.yaml 对齐）：
//   int moe_forward(const void* x, const void* gate_w, const void* w1,
//                   const void* w3, const void* w2, void* y,
//                   int M, int H, int I, cudaStream_t stream)
// 返回 0 = 成功；非 0 = 失败（引擎会判 impl-broken，不消耗方向预算）。
//
// 待实现（TODO）：
//   1) gemm1: [M,H] x [H,I] -> gate/up；SwiGLU 合并
//   2) gemm2: [M,I] x [I,H] -> y
//   3) 目标：同 tile（BM128/BN128/BK64）下 2 CTA/CU 驻留（VGPR <= 64/线程），
//      参考 roofline.ceiling.upgrade_path 与 kernels/README.md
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
