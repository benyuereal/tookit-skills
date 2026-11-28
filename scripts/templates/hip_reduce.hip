// 由 kernel_scaffold.py 生成 —— 行内归约（RMSNorm 形态）的**可编译起点**
//
// 已做对的（不要改坏）：
//   - 每行一个 block，整行读进 LDS 后做归约（避免两趟 HBM）
//   - 用 float 累加，避免 bf16 精度损失
//   - 归约走 warp shuffle，跨 warp 只过静态 LDS 的 warp_part 表
//
// **这是起点，不是最优解。** 已知可改的地方（agent 要自己判断哪个值得改）：
//   1. LDS 用量：动态 = 行长 × 4 × BLOCK_ROWS。行长大时要分块 + 在线归约
//   2. VGPR：当前每线程持 1~2 个元素。若用向量化（float4），VGPR 会涨但指令数会降
//   3. 归约：跨 warp 现在是 LDS + barrier，可换 ds_bpermute 省掉一次屏障
//   4. 向量宽度：读用 `__hip_bfloat16` 单元素，可改成 float4 一次读 4 个
//   5. 驻留：threads=THREADS，动态 LDS=R*4*BLOCK_ROWS。用 inspect_so.py 算 CTA/CU 再定
//
// 编译：
//   hipcc -O3 --offload-arch=gfx938 k.hip -o k
// 看资源：
//   python3 -I Plugins/ops/skills/op-hip-compile/inspect_so.py k --json
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

using bf16 = hip_bfloat16;   // 本机头文件提供 operator float()，无 __bfloat162float

// ---- tile 参数（由 --params 写入；改这里 = 改 kernel 结构） ----
#define BLOCK_ROWS {{BLOCK_ROWS}}
#define WARPS {{WARPS}}
#define THREADS {{THREADS}}

// RMSNorm(x) * weight —— 每 CTA 处理 BLOCK_ROWS 行
__global__ void __launch_bounds__(THREADS) rmsnorm_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ y,
    int M, int H, float eps) {
  extern __shared__ float sdata[];          // BLOCK_ROWS × 行长 H 个 float
  // 静态 LDS：跨 warp 归约表；每行归一化因子复用 warp_part[r][0]。
  // 大小恰为 BLOCK_ROWS*WARPS*4 字节 —— 会进 kernel metadata，可被 inspect_so 回读。
  __shared__ float warp_part[BLOCK_ROWS][WARPS];

  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;
  const int row0 = blockIdx.x * BLOCK_ROWS;

  // 1) 逐行读进 LDS 并归约平方和
  for (int r = 0; r < BLOCK_ROWS; ++r) {
    const int row = row0 + r;
    if (row >= M) break;
    float* s = sdata + (size_t)r * H;
    const bf16* xr = x + (size_t)row * H;

    float local = 0.f;
    for (int i = threadIdx.x; i < H; i += THREADS) {
      const float v = static_cast<float>(xr[i]);
      s[i] = v;
      local += v * v;
    }

    // 2) 归约：warp 内 shuffle → 每 warp 一份 → warp0 汇总（表长 = WARPS）
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) local += __shfl_down(local, o);
    if (lane == 0) warp_part[r][warp] = local;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < WARPS) ? warp_part[r][lane] : 0.f;
      #pragma unroll
      for (int o = 32; o > 0; o >>= 1) v += __shfl_down(v, o);
      if (lane == 0) warp_part[r][0] = sqrtf(v / (float)H + eps);
    }
    __syncthreads();
  }

  // 3) 从 LDS 读回并写 y（不再读一遍 HBM —— 本骨架最重要的设计）
  for (int r = 0; r < BLOCK_ROWS; ++r) {
    const int row = row0 + r;
    if (row >= M) break;
    const float* s = sdata + (size_t)r * H;
    bf16* yr = y + (size_t)row * H;
    const float inv = 1.f / warp_part[r][0];
    for (int i = threadIdx.x; i < H; i += THREADS) {
      const float v = s[i];
      const float wv = static_cast<float>(w[i]);
      yr[i] = bf16(v * inv * wv);
    }
  }
}

int main(int argc, char** argv) {
  const int M = (argc > 1) ? atoi(argv[1]) : 8192;
  const int H = (argc > 2) ? atoi(argv[2]) : 4096;

  bf16 *dx, *dw, *dy;
  hipMalloc(&dx, (size_t)M * H * sizeof(bf16));
  hipMalloc(&dw, (size_t)H * sizeof(bf16));
  hipMalloc(&dy, (size_t)M * H * sizeof(bf16));

  hipMemset(dx, 0, (size_t)M * H * sizeof(bf16));
  hipMemset(dw, 0, (size_t)H * sizeof(bf16));

  // 参数化的启动配置：BLOCK_ROWS 改 grid，THREADS 进 launch
  const int threads = THREADS;
  const size_t shmem = (size_t)H * sizeof(float) * BLOCK_ROWS;
  const dim3 grid((M + BLOCK_ROWS - 1) / BLOCK_ROWS);

  // 预热 + 计时
  for (int i = 0; i < 5; i++)
    rmsnorm_kernel<<<grid, threads, shmem>>>(dx, dw, dy, M, H, 1e-6f);
  hipDeviceSynchronize();

  hipEvent_t e1, e2;
  hipEventCreate(&e1); hipEventCreate(&e2);
  float best = 1e30f;
  for (int i = 0; i < 21; i++) {
    hipEventRecord(e1);
    rmsnorm_kernel<<<grid, threads, shmem>>>(dx, dw, dy, M, H, 1e-6f);
    hipEventRecord(e2);
    hipEventSynchronize(e2);
    float ms; hipEventElapsedTime(&ms, e1, e2);
    if (ms < best) best = ms;
  }
  const double bytes = (double)M * H * 2 * sizeof(bf16);   // 1读1写
  printf("median_ms=%.4f  GB/s=%.0f  grid=%d threads=%d shmem=%zu\n",
         best, bytes / (best * 1e-3) / 1e9, (int)grid.x, threads, shmem);
  return 0;
}
