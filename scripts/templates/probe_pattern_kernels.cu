
#include <hip/hip_runtime.h>
// k_linear：参照组，完全线性 grid-stride 16 B 读。
// k_pattern：被测模式，CTA 持 tile_rows 行（工作集须 > L2），外层 kb 推进 run 起点，
//            内层线程在 (行, run 内 16 B 块) 上交错。
__global__ void __launch_bounds__(1024) k_linear(const int4* __restrict__ x, long n4,
                                                 float* __restrict__ out) {
  int4 a = make_int4(0, 0, 0, 0);
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x, st = (long)gridDim.x * blockDim.x;
  for (; i < n4; i += st) { int4 v = x[i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
  if ((threadIdx.x & 63) == 0) out[blockIdx.x] = (float)(a.x + a.y + a.z + a.w);
}
__global__ void __launch_bounds__(1024) k_pattern(const char* __restrict__ x,
        float* __restrict__ out, int tile_rows, int row_bytes, int log_cpr, int nkb) {
  const char* base = x + (size_t)blockIdx.x * tile_rows * row_bytes;
  const int cpr = 1 << log_cpr, total = tile_rows << log_cpr;
  int4 a = make_int4(0, 0, 0, 0);
  for (int kb = 0; kb < nkb; ++kb)
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
      int4 v = *(const int4*)(base + (size_t)(i >> log_cpr) * row_bytes
                 + (size_t)kb * (cpr << 4) + (size_t)(i & (cpr - 1)) * 16);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
  if ((threadIdx.x & 63) == 0) out[blockIdx.x] = (float)(a.x + a.y + a.z + a.w);
}
// 两个 host 侧入口：一个给线性参照，一个给 run 模式；都返回 hipGetLastError()。
extern "C" int pp_linear(const void* x, long bytes, void* out, int grid, int blk) {
  hipLaunchKernelGGL(k_linear, dim3((unsigned)grid), dim3((unsigned)blk), 0, 0,
                     (const int4*)x, bytes / 16, (float*)out);
  return (int)hipGetLastError();
}
extern "C" int pp_pattern(const void* x, void* out, int rows_total, int row_bytes,
                          int run_bytes, int tile_rows, int blk) {
  int grid = rows_total / tile_rows, nkb = row_bytes / run_bytes, lc = 0;
  if (grid < 1) return -1;
  while ((1 << lc) < run_bytes / 16) lc++;
  hipLaunchKernelGGL(k_pattern, dim3((unsigned)grid), dim3((unsigned)blk), 0, 0,
                     (const char*)x, (float*)out, tile_rows, row_bytes, lc, nkb);
  return (int)hipGetLastError();
}
