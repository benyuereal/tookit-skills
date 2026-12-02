// MoE gating: softmax over E(<=64) + top-K(8)，单 block 一行。
// 目标是**压掉每次调用的 Python/Triton 派发**：kernel 本身很小，胜负在 launch 前的那几微秒。
#include <hip/hip_runtime.h>
#include <math.h>

#define MAXE 64
#define MAXK 8

__global__ void gating_topk_kernel(const float* __restrict__ g,
                                   float* __restrict__ w,
                                   int* __restrict__ idx,
                                   int M, int E, int K) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;            // blockDim.x == MAXE
    const float NEG = -INFINITY;

    __shared__ float smax[MAXE];
    __shared__ float ssum[MAXE];
    __shared__ float sval[MAXE];
    __shared__ int   sidx[MAXE];

    float x = (tid < E) ? g[(size_t)row * E + tid] : NEG;

    // ---- softmax ----
    smax[tid] = x;
    __syncthreads();
    for (int s = MAXE / 2; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    float m = smax[0];
    float e = (tid < E) ? __expf(x - m) : 0.0f;
    ssum[tid] = e;
    __syncthreads();
    for (int s = MAXE / 2; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    float inv = 1.0f / ssum[0];
    float p = (tid < E) ? e * inv : NEG;

    // ---- top-K：每轮 block 归约 (value,index)，赢家置 -inf ----
    for (int k = 0; k < K; ++k) {
        sval[tid] = p;
        sidx[tid] = tid;
        __syncthreads();
        for (int s = MAXE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                // 并列取较小索引；保持与参考实现一致的稳定序
                bool take = (sval[tid + s] > sval[tid]) ||
                            (sval[tid + s] == sval[tid] && sidx[tid + s] < sidx[tid]);
                if (take) { sval[tid] = sval[tid + s]; sidx[tid] = sidx[tid + s]; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            w[(size_t)row * K + k] = sval[0];
            idx[(size_t)row * K + k] = sidx[0];
        }
        // 赢家从候选集中去掉（只有它自己那一 lane 知道）
        if (tid == sidx[0]) p = NEG;
        __syncthreads();
    }
}

extern "C" int gating_topk_launch(const void* g, void* w, void* idx,
                                  int M, int E, int K) {
    if (E > MAXE || K > MAXK) return -1;
    gating_topk_kernel<<<M, MAXE>>>((const float*)g, (float*)w, (int*)idx, M, E, K);
    return 0;
}
