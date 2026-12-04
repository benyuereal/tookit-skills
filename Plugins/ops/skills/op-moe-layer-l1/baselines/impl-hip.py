"""impl-hip: impl-q + 手写 HIP combine kernel（替换 Triton _combine）。

combine 段：y[m,n] = sum_k c3[m*TOPK+k, n]（fp32 累加，输出 bf16），
并把路由计数器 counts 清零。HIP kernel 直接跑在 HIP 上，不经 Triton codegen。
"""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _ilu

_B = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    sp = _ilu.spec_from_file_location("_hipmod_" + name, os.path.join(_B, name + ".py"))
    m = _ilu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


Q = _load("impl-q")
K = Q.A.K

_CPP = "torch::Tensor moe_combine(torch::Tensor c3, torch::Tensor y, torch::Tensor counts, int64_t topk);"
_CU = r'''
#include <torch/extension.h>
#include <c10/util/BFloat16.h>
#include <hip/hip_runtime.h>

__global__ void moe_combine_k(const at::BFloat16* __restrict__ c3,
                              at::BFloat16* __restrict__ y,
                              int* __restrict__ counts,
                              long total, int H, int TOPK, int E) {
    if (blockIdx.x == 0 && threadIdx.x < E) counts[threadIdx.x] = 0;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    long m = i / H;
    int n = (int)(i - m * H);
    float acc = 0.f;
    for (int k = 0; k < TOPK; ++k)
        acc += static_cast<float>(c3[(m * TOPK + k) * H + n]);
    y[i] = at::BFloat16(acc);
}

torch::Tensor moe_combine(torch::Tensor c3, torch::Tensor y, torch::Tensor counts, int64_t topk) {
    long M = y.size(0), H = y.size(1);
    long total = M * H;
    int threads = 256;
    long blocks = (total + threads - 1) / threads;
    moe_combine_k<<<(unsigned)blocks, threads>>>(
        c3.data_ptr<at::BFloat16>(), y.data_ptr<at::BFloat16>(),
        counts.data_ptr<int>(), total, (int)H, (int)topk, (int)counts.numel());
    return y;
}
'''

_mod = None


def _hip():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        _mod = load_inline(name="moe_combine_hip", cpp_sources=_CPP,
                           cuda_sources=_CU, functions=["moe_combine"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _mod


class _Layer(Q._Layer):
    def __init__(self):
        super().__init__({"BM": 16})
        self._h = _hip()

    def _eager(self, x, gw, w13, w2, M, b, out):
        c = self.cfg
        g = c["gate"]
        K._gate_route[(triton.cdiv(M, g["BM"]),)](
            x, gw, b["wts"], b["sorted_tok"], b["counts"],
            M, b["cap"], H=Q.A.H, E=Q.A.E, TOPK=Q.A.TOPK, BM=g["BM"],
            BK=g["BK"], EP=g["EP"], num_warps=g["num_warps"],
            num_stages=g["num_stages"])
        g1 = c["g1"]
        nbm1 = triton.cdiv(M * Q.A.TOPK, g1["BM"]) + Q.A.E
        K._gemm1_swiglu[(nbm1 * ((2 * Q.A.I) // g1["BN"]),)](
            x, w13, b["h"], b["sorted_tok"], b["counts"], b["cap"],
            H=Q.A.H, I=Q.A.I, E=Q.A.E, TOPK=Q.A.TOPK,
            BM=g1["BM"], BN=g1["BN"], BK=g1["BK"],
            num_warps=g1["num_warps"], num_stages=g1["num_stages"])
        g2 = c["g2"]
        nbm2 = triton.cdiv(M * Q.A.TOPK, g2["BM"]) + Q.A.E
        K._gemm2[(nbm2 * (Q.A.H // g2["BN"]),)](
            b["h"], w2, b["c3"], b["wts"], b["sorted_tok"], b["counts"], b["cap"],
            H=Q.A.H, I=Q.A.I, E=Q.A.E, TOPK=Q.A.TOPK,
            BM=g2["BM"], BN=g2["BN"], BK=g2["BK"],
            num_warps=g2["num_warps"], num_stages=g2["num_stages"])
        self._h.moe_combine(b["c3"], out, b["counts"], Q.A.TOPK)


_DEFAULT = None


def moe_layer(x, gate_w, w1, w3, w2, y=None):
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = _Layer()
    return _DEFAULT.run(x, gate_w, w1, w3, w2, y=y)
