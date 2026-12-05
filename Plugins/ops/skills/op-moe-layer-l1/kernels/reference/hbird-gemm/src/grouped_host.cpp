// Host entry for the grouped (MoE) fp8 expert GEMM.
//
// One launch covers every expert hit in the step: grid = (N / (32*NW), G) with
// blockIdx.y = expert.  Experts with zero routed rows exit before touching
// memory, so the launch can cover all G experts without building a tile list --
// the routing distribution changes every step, and a list would cost a scan plus
// an indirect launch for no benefit at these sizes (1080 CTAs at G=135 hit,
// N=2048, NW=8).
//
// ABI is ctypes-friendly and deliberately dumb: every pointer is a device
// pointer, no allocation, no stream-capture games.
//
// Kernel declarations use void* exactly like src/dispatch.cpp does, so this
// file needs no device headers.
#include <hip/hip_runtime.h>

extern "C" __global__ void gemm_grouped_1(void*, void*, void*, const float*,
                                          const float*, const int*, const int*,
                                          int, int);
extern "C" __global__ void gemm_grouped_2(void*, void*, void*, const float*,
                                          const float*, const int*, const int*,
                                          int, int);
extern "C" __global__ void gemm_grouped_4(void*, void*, void*, const float*,
                                          const float*, const int*, const int*,
                                          int, int);
extern "C" __global__ void gemm_grouped_8(void*, void*, void*, const float*,
                                          const float*, const int*, const int*,
                                          int, int);

namespace {

// NW is compile-time (it sizes the CTA and the epilogue LDS slab), so the band
// is a choice among four kernels rather than a runtime argument.
int plan_nw(int N, int K, int nw_req) {
  if (K <= 0 || (K & 127) != 0) return 0;   // the body eats two 64-wide blocks
  if (N <= 0) return 0;
  int nw = nw_req;
  // Auto prefers 2 waves: measured at 32 tokens on gfx938, gate 2048x4096
  // 659 us at nw=2 vs 705 at nw=8 and down 4096x2048 582 vs 600 (ABBA, one
  // window).  Narrow bands mean more CTAs (134*64 at nw=2, N=2048) and that
  // occupancy -- not burst width -- is what covers the HBM latency: the 8-wave
  // CTA's contiguous 16 KB per k-block buys nothing it does not lose to having
  // a quarter of the CTAs.
  if (nw <= 0) {
    for (int c : {2, 1, 4, 8})
      if ((N % (32 * c)) == 0) { nw = c; break; }
  }
  if (nw != 1 && nw != 2 && nw != 4 && nw != 8) return 0;
  if ((N % (32 * nw)) != 0) return 0;
  return nw;
}

}  // namespace

// counts: M_e per expert (int32, G); offs: first route row of expert e (int32,
// G, route-major, offs[e] + counts[e] <= rows of A).  scale_b is G*N floats,
// expert-major; A, C and scale_a are route-major.  Returns 0 on success, <0 if
// the shape is refused (nothing is launched).
extern "C" int hcu_grouped_fp8_gemm(const void* A, const void* Bp, void* C,
                                    const float* scale_a, const float* scale_b,
                                    const int* counts, const int* offs, int G,
                                    int N, int K, int nw, void* stream) {
  const int pnw = plan_nw(N, K, nw);
  if (pnw == 0 || G <= 0) return -1;
  if (A == nullptr || Bp == nullptr || C == nullptr || scale_a == nullptr ||
      scale_b == nullptr || counts == nullptr || offs == nullptr)
    return -2;
  // Zero routed rows (every expert empty): nothing to compute, and the A/C
  // buffers may legitimately be null in that case.  Launching would build a
  // wave buffer resource over a null base and page-fault the card (hit live
  // under EP=8, tokens=1: XID 81, vmfault va 0x0), so refuse *and* tell the
  // caller this is an empty dispatch rather than a bad shape.
  {
    int total = 0;
    for (int e = 0; e < G && total == 0; ++e) total += counts[e];
    if (total == 0) return -3;
  }

  hipStream_t s = (hipStream_t)stream;
  const dim3 grid((unsigned)(N / (32 * pnw)), (unsigned)G);
  const dim3 blk((unsigned)(64 * pnw));
  const int lds = pnw * 2048;   // epilogue slab; the 2 KB of A stages fit inside

  void* a = const_cast<void*>(A);
  void* b = const_cast<void*>(Bp);
  switch (pnw) {
    case 1:
      hipLaunchKernelGGL(gemm_grouped_1, grid, blk, lds, s, a, b, C, scale_a,
                         scale_b, counts, offs, N, K);
      break;
    case 2:
      hipLaunchKernelGGL(gemm_grouped_2, grid, blk, lds, s, a, b, C, scale_a,
                         scale_b, counts, offs, N, K);
      break;
    case 4:
      hipLaunchKernelGGL(gemm_grouped_4, grid, blk, lds, s, a, b, C, scale_a,
                         scale_b, counts, offs, N, K);
      break;
    default:
      hipLaunchKernelGGL(gemm_grouped_8, grid, blk, lds, s, a, b, C, scale_a,
                         scale_b, counts, offs, N, K);
      break;
  }
  return 0;
}

// The same guard without launching, so the bench can assert that a refused
// shape is refused by the plan and not by a silent wrong answer.  Returns the
// bandwidth it would pick, or -1.
extern "C" int hcu_grouped_fp8_plan(int N, int K, int nw) {
  return plan_nw(N, K, nw);
}
