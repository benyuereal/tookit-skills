// silu_mul 的 HIP 变体（vec4）：2 读 1 写，R2W1 分母 1730 GB/s。
//
// 为什么值得写（先算账，不是「换个语言碰运气」）：
//   · Triton 融合版本机实测 1318 GB/s = R2W1 峰值的 76%（152.7 µs @ 8192x4096）
//   · torch 的 elementwise 派发只有 568 GB/s —— 它根本不是基线
//   · 剩下 24% 全在访存流水：Triton 每 program 一次性 load/cvt/compute/store，
//     load 的 latency 只有同一 wave 内其它 program 能填；HIP 版用**显式多级
//     in-flight**（每线程 N 组 → 全部 load 一次发出去，再统一计算/写回），
//     把在飞字节数抬上去。
//
// 单位：一次处理 8 个 bf16 = 16 B = 一个 float4（保证 16B 对齐的向量访存）。
//   坑：写成「4 个 bf16 = float4」会让指针按 16B 步进而实际只占 8B，
//   读越界、写错位（本机实测 index 4 起就错，且因为读的是垃圾、在飞字节反而暴涨）。
//
// 数值：silu 用 __expf，fp32 中间量，输出 bf16 舍入一次。

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

using bf16 = hip_bfloat16;

// 每线程处理的 16B 组数。4 组 = 64B/线程/张量。
#ifndef SILU_UNROLL
#define SILU_UNROLL 1
#endif

#define VEC 8                      // 每组的 bf16 元素数（16 B）

__global__ void silu_mul_kernel(const bf16* __restrict__ x1,
                                const bf16* __restrict__ x2,
                                bf16* __restrict__ y,
                                long n_vec) {
    const long stride = (long)gridDim.x * blockDim.x;
    long v0 = (long)blockIdx.x * blockDim.x + threadIdx.x;

    // 网格-步进：每个线程循环处理多批，**尾部由 v < n_vec 判断**。
    // 坑（本机实测）：早先版本把 grid 截到 CU*8 却仍按「一批走完」写，
    // 只覆盖 1/8 的元素 —— 快得离谱且结果错。持久化写法必须循环。
    for (long base = v0; base < n_vec; base += stride * SILU_UNROLL) {
        float4 v1[SILU_UNROLL];
        float4 v2[SILU_UNROLL];
        long idx[SILU_UNROLL];

        // 阶段 1：所有 load 一次发出去，让 2*UNROLL 条向量 load 同时在飞。
#pragma unroll
        for (int u = 0; u < SILU_UNROLL; ++u) {
            long v = base + (long)u * stride;
            idx[u] = v;
            if (v < n_vec) {
                v1[u] = reinterpret_cast<const float4*>(x1)[v];
                v2[u] = reinterpret_cast<const float4*>(x2)[v];
            }
        }

        // 阶段 2：计算 + 写回
#pragma unroll
        for (int u = 0; u < SILU_UNROLL; ++u) {
            if (idx[u] >= n_vec) continue;
            const bf16* s1 = reinterpret_cast<const bf16*>(&v1[u]);
            const bf16* s2 = reinterpret_cast<const bf16*>(&v2[u]);
            float4 out;
            bf16* so = reinterpret_cast<bf16*>(&out);
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float x = float(s1[i]);
                float s = x / (1.0f + __expf(-x));
                so[i] = bf16(s * float(s2[i]));
            }
            reinterpret_cast<float4*>(y)[idx[u]] = out;
        }
    }
}

extern "C" void silu_vec4_launch(const void* x1, const void* x2, void* y,
                                 long n_elem, void* stream) {
    if (n_elem % VEC != 0) return;         // 调用方保证 VEC 对齐（8192x4096 满足）
    long n_vec = n_elem / VEC;
    int threads = 256;
    long want = (n_vec + (long)threads * SILU_UNROLL - 1) / ((long)threads * SILU_UNROLL);
    int sms = 0;
    (void)hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, 0);
    long cap = (long)(sms > 0 ? sms : 64) * 8;      // 8 波上限，避免调度反噬
    int blocks = (int)(want > cap ? cap : (want < 1 ? 1 : want));
    silu_mul_kernel<<<blocks, threads, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<const bf16*>(x1), reinterpret_cast<const bf16*>(x2),
        reinterpret_cast<bf16*>(y), n_vec);
}
