#include <hip/hip_runtime.h>
#include <tl_templates/hcu/hcu_fp8.h>
#include <tl_templates/hcu/atomic.h>
#include <tl_templates/hcu/mls/tilelang_mls_base.hpp>
#include <tl_templates/hcu/gemm_mls.h>
#include <tl_templates/hcu/copy.h>
#include <tl_templates/hcu/reduce.h>
#include <tl_templates/hcu/scan.h>
#include <tl_templates/hcu/threadblock_swizzle.h>
#include <tl_templates/hcu/debug.h>
#include <tl_templates/hcu/barrier.h>
#include <tl_templates/hcu/mls/tilelang_ds_read_format.hpp>
#include "decode_common.cuh"

// bf16 GEMM microkernel -- the 128-row decode tile, bf16 twin of
// decode128_fp8.hip.  Same argument as decode32_bf16: choose the k-block in
// *bytes* (64 B of a row) and not in elements, and every buffer, stride,
// pack layout and pipeline stage is byte-for-byte the fp8 kernel's:
//
//   fp8 : mmac 16x16x32, k-block = 64 k-elements = 64 B/row, 4 ki per k-block;
//   bf16: mmac 16x16x16, k-block = 32 k-elements = 64 B/row, 2 ki per k-block.
//
// A stage 2 x 8 KB, per-lane A copy one 16 B chunk per pass, B 32 B/lane per
// k-block in fragment order, C_l 64 f32/lane, split-K planes and ksum
// unchanged.  Only the mmac builtin, the LDS descriptor (16-bit,
// gfx938_mls_32x32_trans_b16, Alt = 1) and the element interpretation change.
//
// Why the tile is 128 rows: B traffic is per (n-tile, k-block) per CTA, so a
// 128-row tile reads the weights exactly once at M = 128, the minimum any
// tiling can do.  At M = 65..127 the padded 128-row tile still reads B once;
// the waste is on A and on the mmac, not on the memory the roofline is set by.
//
// Runtime shape: M <= 128, K % 128 == 0 (two 64-element k-block pairs per
// pipeline turn... see note below), N % (32 * nw) == 0, M * N < 2^31.
//
// NOTE on K: a pipeline turn consumes two k-blocks, i.e. 64 k-elements for
// bf16 (fp8: 128).  K % 64 == 0 is what the body needs; the guard is written
// at the call site so it matches DEC_K_RANGE_BF16's nk = K >> 6.

typedef tl::sequence<128, 32> SQ_MK;   // full LDS tile (stage) shape
typedef tl::sequence<32, 32>  SQ_Q;    // 32-row sub-quarter = 2 m-frags = 8 dwords
typedef tl::sequence<32, 32>  SQ_TILE;

// A fragment read of one sub-quarter from stage `ST` (8192 B = 4096 bf16).
#define RD_A(q, buf, ST)                                                       \
  tl::mls::ds_read_format_tensor_a<SQ_MK, SQ_Q, SQ_TILE, 1, 8, 1, bfloat16_t, 1, \
                                   true, tl::hcu_target_enum::gfx938>(          \
      (&(((bfloat16_t*)A_s)[(ST) * 4096])), (&((buf)[0])), 0, (q) * 32, 0)

// 8 mmacs of sub-quarter sq: 2 m-frags x 2 n-frags x 2 ki (each mmac K = 16).
#define SQ_MMAC(sq, buf, SLOT)                                                 \
  _Pragma("unroll") for (int ki = 0; ki < 2; ++ki)                             \
      _Pragma("unroll") for (int mi = 0; mi < 2; ++mi)                         \
          _Pragma("unroll") for (int j = 0; j < 2; ++j)                        \
              ((float32x4*)C_l)[(((sq) * 2 + mi) * 2 + j)] =                   \
                  __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(                \
                      *((const bfloat16x4_vec*)(buf) + (ki * 2 + mi)),         \
                      *((const bfloat16x4_vec*)(B_l) + (ki * 2 + j) + (SLOT) * 4), \
                      ((float32x4*)C_l)[(((sq) * 2 + mi) * 2 + j)], 1, 0);

// B prefetch, 2 x 16 B per lane per k-block (32 B = 4 fragments of 8 B).
// Byte strides are identical to the fp8 twin: a 256-column group x 32 k x 2 B
// is 16 KB per k-block, and the per-lane 32 B is contiguous inside it.
#define BF_BLD1(D, OFF)                                                        \
  asm volatile("buffer_load_dwordx4 %[d], %[a], %[r], 0 offen;\n\t"             \
               : [d] "=&v"(D)                                                  \
               : [a] "v"(OFF), [r] "s"(resB))
#define BF_BLD1_SLC(D, OFF)                                                    \
  asm volatile("buffer_load_dwordx4 %[d], %[a], %[r], 0 offen slc;\n\t"         \
               : [d] "=&v"(D)                                                  \
               : [a] "v"(OFF), [r] "s"(resB))

// `SLC` marks the B loads evict-first: B is streamed once, packed A is read
// again by every CTA of the same band (83-167 MB of L2 hits), and the plane
// writes want the cache too.  The hint is a compile-time axis so the shipping
// form keeps its instruction stream; the SLC entries are separate symbols.
#define BF_BLOAD(kb, SLOT)                                                     \
  {                                                                            \
    const int boff_ = (kb) * (b_ng * 16384) + b_lane_off;                      \
    int32x4_t q0_, q1_;                                                        \
    if constexpr (SLC) {                                                       \
      BF_BLD1_SLC(q0_, boff_);                                                 \
      BF_BLD1_SLC(q1_, boff_ + 16);                                            \
    } else {                                                                   \
      BF_BLD1(q0_, boff_);                                                     \
      BF_BLD1(q1_, boff_ + 16);                                                \
    }                                                                          \
    *(int32x4_t*)(B_l + (SLOT) * 16 + 0) = q0_;                                \
    *(int32x4_t*)(B_l + (SLOT) * 16 + 8) = q1_;                                \
  }

#define BODY(ST, NX, k, LAST)                                                  \
  {                                                                            \
    if (!(LAST)) {                                                             \
      COPY_K((k) + 1, NX);                                                     \
      BF_BLOAD((k) + 1, NX);                                                   \
    }                                                                          \
    RD_A(0, As0, ST);                                                          \
    RD_A(1, As1, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(0, As0, ST);                                                       \
    RD_A(2, As2, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(1, As1, ST);                                                       \
    RD_A(3, As0, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(2, As2, ST);                                                       \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                         \
    SQ_MMAC(3, As0, ST);                                                       \
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                           \
    __syncthreads();                                                           \
  }

// Split-K ranges over pairs of 32-wide k-blocks: K elements / 64 per pair.
#define DEC_K_RANGE_BF16(K)                                                    \
  const int nk = (K) >> 6;                                                     \
  const int per = (nk + (int)gridDim.y - 1) / (int)gridDim.y;                  \
  const int kk0 = (int)blockIdx.y * per;                                       \
  const int kk1 = (kk0 + per < nk) ? kk0 + per : nk;

// (dr) The same range over an explicit (slice, slice count).  Only the folded
// chunk uses it: its slice is the one the fold assigned, not blockIdx.y.
#define DEC_K_RANGE_BF16_AT(K, BY, NY)                                         \
  const int nk = (K) >> 6;                                                     \
  const int per = (nk + (NY) - 1) / (NY);                                      \
  const int kk0 = (BY) * per;                                                  \
  const int kk1 = (kk0 + per < nk) ? kk0 + per : nk;

// EDGE = the tile is taller than the problem (M = 65..127 runs as one padded
// 128-row tile with A rows M..127 packed as zero), so every C store predicates
// on the true M; A addressing uses the padded height PM instead.
// TAIL = the two-launch grid's leftover bands.  The main launch stops at whole
// 64-CTA rounds, so its last `tiles % 64` 256-column groups are handled by a
// second launch that reads them straight out of the *same* packed B: `BAND0`
// is the main launch's last band + 1, and `BNG` is the full packed group count
// the k-block stride is built from.  Nothing is packed twice; the tail's own
// `N` is only its column count, which is the width of its fp32 plane buffer
// (scale_a == nullptr), so the two widths never meet.
template <bool EDGE, bool TAIL = false, bool SLC = false>
__device__ __forceinline__ void gemm_128_bf16(bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B, bfloat16_t* __restrict__ C, float* __restrict__ scale_a, float* __restrict__ scale_b, int M, int N, int K, int PM, int BNG = 0, int BAND0 = 0,
                                             int tbx = -1, int tby = -1, int tsp = 0) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* A_s = ((void*)((char*)buf_dyn_shmem + 0));   // 2 stages x 8 KB
  float C_l[64];
  bfloat16_t As0[16];      // 3 read buffers x 8 dwords (24 dwords < 32)
  bfloat16_t As1[16];
  bfloat16_t As2[16];
  bfloat16_t B_l[32];      // 3 stages x 4 fragments x 8 B

  const int lane = (int)(threadIdx.x & 63);
  const int wv = (int)(threadIdx.x >> 6);
  const int nw = (int)(blockDim.x >> 6);           // waves per CTA
  // (dr) Folded task: a main-launch CTA can also carry one tail chunk, so the
  // TAIL path takes its (tile, slice) from the caller instead of the grid.
  // The non-TAIL instantiation is untouched (compile-time branch), which is why
  // this landing leaves every shipped 128-row symbol's codegen alone.
  int bx_ = (int)blockIdx.x;
  int by_ = (int)blockIdx.y;
  int ny_ = (int)gridDim.y;
  if constexpr (TAIL) {
    if (tbx >= 0) bx_ = tbx;
    if (tby >= 0) by_ = tby;
    if (tsp > 0) ny_ = tsp;
  }
  const int band = BAND0 + bx_ * nw + wv;         // global 32-column band
  if (PM < 16 * nw) return;
  const int a_kb = (PM >> 1) * 128;                // packed A bytes per k-block = PM*64
  // A is bf16: the resource bound is PM * K * 2 bytes.
  const int32x4_t resA = tl::make_wave_buffer_resource(
      (const void*)A, (unsigned)(2ul * (unsigned long)PM * (unsigned long)K));
  // The A copy is split into 1 KB runs of 64 chunks (one run = one wave pass:
  // 64 lanes x 16 B, LDS destination m0 + lane * 16, so m0 must be wave
  // uniform).  A k-block is PM*4 chunks = (PM/16) runs; wave `wv` takes the
  // contiguous range [(wv*runs)/nw, ((wv+1)*runs)/nw).  For nw = 1/2/4/8 this
  // reproduces the old wave-private 1024*passes mapping byte for byte; for
  // nw = 5 it gives 2 runs to four waves and none to the fifth, which is what
  // makes a 128-CTA grid (nw = 5, split = 4) correct.
  const int runs = PM >> 4;                        // 1 KB runs per k-block
  const int runs_begin = (wv * runs) / nw;
  const int runs_end = ((wv + 1) * runs) / nw;
  const int cbase = runs_begin * 64 + lane;
  const unsigned a_lds_s = (unsigned)__builtin_amdgcn_readfirstlane((unsigned long)(uintptr_t)A_s);
  const int b_ng = TAIL ? BNG : ((N + 255) >> 8);  // 256-column groups in packed B
  // 16 KB per 256-column group per k-block, 2 KB per 32-column band; in bf16
  // elements that is 8192 and 1024.
  const bfloat16_t* const B_wave = B + (unsigned long)(band >> 3) * 8192u
                                     + (unsigned long)(band & 7) * 1024u;
  const int32x4_t resB = tl::make_wave_buffer_resource((const void*)B_wave);
  const int b_lane_off = lane * 32;
  const int mb = 0;   // one M tile per CTA: M <= 128 only
  const int nb = bx_ * 32 * nw;

#define COPY_K(kb, ST)                                                         \
  {                                                                            \
    const unsigned m0_ = a_lds_s + (ST) * 8192u;                               \
    for (int r_ = runs_begin; r_ < runs_end; ++r_) {                           \
      DEC_G2L(resA, (kb) * a_kb + (cbase + (r_ - runs_begin) * 64) * 16,       \
              m0_ + (unsigned)(r_ * 1024));                                    \
    }                                                                          \
  }

  DEC_INIT_C(C_l, 16);
  DEC_K_RANGE_BF16_AT(K, by_, ny_);

  if (kk0 < kk1) {
    COPY_K(kk0 * 2, 0);
    BF_BLOAD(kk0 * 2, 0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

#pragma unroll 1
    for (int kk = kk0; kk < kk1; ++kk) {
      const int k = kk * 2;
      BODY(0, 1, k, false)
      BODY(1, 0, k + 1, kk == kk1 - 1)
    }
  }

  dec_epilogue<16, EDGE>(C_l, A_s, C, scale_a, scale_b, M, N, lane, wv, nb, mb,
                         by_);
}

// ---------------------------------------------------------------------------
// Depth-2 B prefetch (four slots), an alternative backing for the same tile.
//
// The shipped body above issues the B load for block k+1 and then waits
// `vmcnt(0)` at the bottom of block k, so that load has one body (~0.85 us at
// S = 6) to cover a DRAM latency of ~1.4 us under load.  That wait is the
// residual gap to the bandwidth roofline: it is what makes 120 CTAs reach
// 1359 GB/s instead of 1687.  Four slots let block k+2 be issued at block k,
// so the wait that retires block m sits at the end of body m-1 and the load
// has two bodies to land.  The rotation is unrolled by four so the slot index
// is a source literal and B_l stays in registers.
#define CORE_P2(ST, SLOT)                                                      \
  {                                                                            \
    RD_A(0, As0, ST);                                                          \
    RD_A(1, As1, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(0, As0, SLOT);                                                     \
    RD_A(2, As2, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(1, As1, SLOT);                                                     \
    RD_A(3, As0, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(2, As2, SLOT);                                                     \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                         \
    SQ_MMAC(3, As0, SLOT);                                                     \
  }

// Steady body: five loads outstanding (A copy + B of block k+1 + B of block
// k+2); wait vmcnt(2) leaves the two newest, i.e. forces the copy and B(k+1).
// The prefetch is clamped to the last block of the split so a short split can
// never read past the tensor; the clamped iteration reloads a block that is
// already staged, which is only a duplicate load, never a wrong value.
#define BODY_P2(ST, NX, k, CS, NS)                                             \
  {                                                                            \
    COPY_K((k) + 1, NX);                                                       \
    BF_BLOAD(((k) + 2 < kend) ? ((k) + 2) : (kend - 1), NS);                   \
    CORE_P2(ST, CS);                                                           \
    asm volatile("s_waitcnt vmcnt(2)" ::: "memory");                           \
    __syncthreads();                                                           \
  }

// Tail: nothing newer to prefetch, so drain the copy and the last B load.
#define BODY_T2(ST, SLOT, k, COPY)                                             \
  {                                                                            \
    if (COPY) { COPY_K((k) + 1, (ST) ^ 1); }                                   \
    CORE_P2(ST, SLOT);                                                         \
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                           \
    __syncthreads();                                                           \
  }

template <bool EDGE>
__device__ __forceinline__ void gemm_128_bf16_p2(bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B, bfloat16_t* __restrict__ C, float* __restrict__ scale_a, float* __restrict__ scale_b, int M, int N, int K, int PM) {
  constexpr bool SLC = false;   // the B-load hint is a template axis of the base
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* A_s = ((void*)((char*)buf_dyn_shmem + 0));
  float C_l[64];
  bfloat16_t As0[16];
  bfloat16_t As1[16];
  bfloat16_t As2[16];
  bfloat16_t B_l[64];      // 4 slots x 4 fragments x 8 B

  const int lane = (int)(threadIdx.x & 63);
  const int wv = (int)(threadIdx.x >> 6);
  const int nw = (int)(blockDim.x >> 6);
  const int band = (int)blockIdx.x * nw + wv;
  if (PM < 16 * nw) return;
  const int a_kb = (PM >> 1) * 128;
  const int32x4_t resA = tl::make_wave_buffer_resource(
      (const void*)A, (unsigned)(2ul * (unsigned long)PM * (unsigned long)K));
  const int runs = PM >> 4;
  const int runs_begin = (wv * runs) / nw;
  const int runs_end = ((wv + 1) * runs) / nw;
  const int cbase = runs_begin * 64 + lane;
  const unsigned a_lds_s = (unsigned)__builtin_amdgcn_readfirstlane((unsigned long)(uintptr_t)A_s);
  const int b_ng = (N + 255) >> 8;                 // 256-column groups in packed B
  const bfloat16_t* const B_wave = B + (unsigned long)(band >> 3) * 8192u
                                     + (unsigned long)(band & 7) * 1024u;
  const int32x4_t resB = tl::make_wave_buffer_resource((const void*)B_wave);
  const int b_lane_off = lane * 32;
  const int mb = 0;
  const int nb = (int)blockIdx.x * 32 * nw;

  DEC_INIT_C(C_l, 16);
  DEC_K_RANGE_BF16(K);

  const int nblk = (kk1 - kk0) * 2;      // k-blocks in this split
  if (nblk > 0) {
    const int b0 = kk0 * 2;              // absolute first k-block
    const int kend = b0 + nblk;          // one past this split's last block
    COPY_K(b0, 0);
    BF_BLOAD(b0 + 0, 0);
    BF_BLOAD(b0 + 1, 1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    // Block 0: the only body with no previous block's load to retire, and the
    // only one whose prefetch can fall past the split when the split is very
    // short (nblk <= 2), so it is guarded.
    if (nblk > 2) {
      BODY_P2(0, 1, b0, 0, 2)
    } else {
      // Too short to prefetch two blocks ahead: the prologue already holds
      // blocks 0 and 1, so block 0 only needs its A copy.
      if (nblk > 1) { COPY_K(b0 + 1, 1); }
      CORE_P2(0, 0);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
    }

    int kb = 1;
#pragma unroll 1
    for (; kb + 3 < nblk; kb += 4) {
      BODY_P2(1, 0, b0 + kb + 0, 1, 3)
      BODY_P2(0, 1, b0 + kb + 1, 2, 0)
      BODY_P2(1, 0, b0 + kb + 2, 3, 1)
      BODY_P2(0, 1, b0 + kb + 3, 0, 2)
    }
    // kb is 1 mod 4 here.  Blocks kb and kb+1 are already in flight; block
    // kb+2 is not, so the first tail body still prefetches (bounded) and only
    // the last two bodies are pure drains.
    if (kb + 0 < nblk) {
      if (kb + 2 < nblk) { BODY_P2(1, 0, b0 + kb + 0, 1, 3) }
      else { BODY_T2(1, 1, b0 + kb + 0, kb + 1 < nblk) }
    }
    if (kb + 1 < nblk) { BODY_T2(0, 2, b0 + kb + 1, kb + 2 < nblk) }
    if (kb + 2 < nblk) { BODY_T2(1, 3, b0 + kb + 2, false) }
  }

  dec_epilogue<16, EDGE>(C_l, A_s, C, scale_a, scale_b, M, N, lane, wv, nb, mb);
}

extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_p2(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K) {
  gemm_128_bf16_p2<false>(A, B, C, scale_a, scale_b, M, N, K, M);
}
extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_p2_edge(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM) {
  gemm_128_bf16_p2<true>(A, B, C, scale_a, scale_b, M, N, K, PM);
}

// ---------------------------------------------------------------------------
// (ds) The depth-2 body as the backing for the *tail* task.
//
// The tail launch is 64 CTAs on 64 CUs: one CTA per CU, so nothing co-resident
// covers the B load of the k-block being computed and the shipped body's
// `vmcnt(0)` drain leaves the VMEM pipe half full.  Priced on the tail symbol
// itself (gate_up 128x34816x5120, tail launch alone, min of three profiler
// passes, one process; the arms are ablations of the shipped body, gated by
// `torch.equal` on the whole output):
//
//   shipped body                                          36.6 us   exact
//   B two k-blocks ahead, four slots, `vmcnt(2)`          31.5 us   exact   -5.1 (-14%)
//   ... its `__syncthreads()` removed (null)              27.2 us   nd 166k -9.4
//   ... its A copy removed (null)                         33.4 us   nd 262k -3.2
//   ... its plane stores removed (null)                   30.1 us   nd 262k -6.5
//   ... its drain moved to the next body's top            44.5 us   exact   +7.9
//
// The one removable class is the depth.  It is a measured *no* for the main
// launch of this tile (the p2 body above: depth 2 as the global default costs
// 1-4%), and the launch geometry is the whole reason -- at 2 CTAs/CU the other
// CTA already covers the latency, so the extra slot only buys registers, while
// the tail has no other CTA.  Same body, opposite answer.
//
// The chunk of the (dr) fold is a tail task too (64 of the main launch's 128
// CTAs), so it calls this body as well; the TASK-dispatch sits in the arguments
// (a tile and slice chosen by the caller, `BNG` = the full packed group count),
// exactly as the shipped tail symbol's does.
template <bool EDGE>
__device__ __forceinline__ void gemm_128_bf16_t2(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM, int BNG,
    int BAND0, int tbx = -1, int tby = -1, int tsp = 0) {
  constexpr bool SLC = false;
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* A_s = ((void*)((char*)buf_dyn_shmem + 0));
  float C_l[64];
  bfloat16_t As0[16];
  bfloat16_t As1[16];
  bfloat16_t As2[16];
  bfloat16_t B_l[64];      // 4 slots x 4 fragments x 8 B

  const int lane = (int)(threadIdx.x & 63);
  const int wv = (int)(threadIdx.x >> 6);
  const int nw = (int)(blockDim.x >> 6);
  // Same index-override contract as the base body: the fold's chunk owns a
  // (tile, slice) the launch grid does not describe.
  int bx_ = (int)blockIdx.x;
  int by_ = (int)blockIdx.y;
  int ny_ = (int)gridDim.y;
  if (tbx >= 0) bx_ = tbx;
  if (tby >= 0) by_ = tby;
  if (tsp > 0) ny_ = tsp;
  const int band = BAND0 + bx_ * nw + wv;
  if (PM < 16 * nw) return;
  const int a_kb = (PM >> 1) * 128;
  const int32x4_t resA = tl::make_wave_buffer_resource(
      (const void*)A, (unsigned)(2ul * (unsigned long)PM * (unsigned long)K));
  const int runs = PM >> 4;
  const int runs_begin = (wv * runs) / nw;
  const int runs_end = ((wv + 1) * runs) / nw;
  const int cbase = runs_begin * 64 + lane;
  const unsigned a_lds_s = (unsigned)__builtin_amdgcn_readfirstlane((unsigned long)(uintptr_t)A_s);
  const int b_ng = BNG;                            // the full packed group count
  const bfloat16_t* const B_wave = B + (unsigned long)(band >> 3) * 8192u
                                     + (unsigned long)(band & 7) * 1024u;
  const int32x4_t resB = tl::make_wave_buffer_resource((const void*)B_wave);
  const int b_lane_off = lane * 32;
  const int mb = 0;
  const int nb = bx_ * 32 * nw;

#define COPY_K(kb, ST)                                                         \
  {                                                                            \
    const unsigned m0_ = a_lds_s + (ST) * 8192u;                               \
    for (int r_ = runs_begin; r_ < runs_end; ++r_) {                           \
      DEC_G2L(resA, (kb) * a_kb + (cbase + (r_ - runs_begin) * 64) * 16,       \
              m0_ + (unsigned)(r_ * 1024));                                    \
    }                                                                          \
  }

  DEC_INIT_C(C_l, 16);
  DEC_K_RANGE_BF16_AT(K, by_, ny_);

  const int nblk = (kk1 - kk0) * 2;      // k-blocks in this slice
  if (nblk > 0) {
    const int b0 = kk0 * 2;
    const int kend = b0 + nblk;
    COPY_K(b0, 0);
    BF_BLOAD(b0 + 0, 0);
    BF_BLOAD(b0 + 1, 1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (nblk > 2) {
      BODY_P2(0, 1, b0, 0, 2)
    } else {
      if (nblk > 1) { COPY_K(b0 + 1, 1); }
      CORE_P2(0, 0);
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      __syncthreads();
    }
    int kb = 1;
#pragma unroll 1
    for (; kb + 3 < nblk; kb += 4) {
      BODY_P2(1, 0, b0 + kb + 0, 1, 3)
      BODY_P2(0, 1, b0 + kb + 1, 2, 0)
      BODY_P2(1, 0, b0 + kb + 2, 3, 1)
      BODY_P2(0, 1, b0 + kb + 3, 0, 2)
    }
    if (kb + 0 < nblk) {
      if (kb + 2 < nblk) { BODY_P2(1, 0, b0 + kb + 0, 1, 3) }
      else { BODY_T2(1, 1, b0 + kb + 0, kb + 1 < nblk) }
    }
    if (kb + 1 < nblk) { BODY_T2(0, 2, b0 + kb + 1, kb + 2 < nblk) }
    if (kb + 2 < nblk) { BODY_T2(1, 3, b0 + kb + 2, false) }
  }
#undef COPY_K

  dec_epilogue<16, EDGE>(C_l, A_s, C, scale_a, scale_b, M, N, lane, wv, nb, mb,
                         by_);
}

extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K) {
  gemm_128_bf16<false>(A, B, C, scale_a, scale_b, M, N, K, M);
}
extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_edge(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM) {
  gemm_128_bf16<true>(A, B, C, scale_a, scale_b, M, N, K, PM);
}

// The same body with evict-first B loads (see BF_BLOAD).  Bit-identical output:
// a cache hint changes no value.
extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_slc(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K) {
  gemm_128_bf16<false, false, true>(A, B, C, scale_a, scale_b, M, N, K, M);
}
extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_slc_edge(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM) {
  gemm_128_bf16<true, false, true>(A, B, C, scale_a, scale_b, M, N, K, PM);
}

// Two-launch tail: bands [BAND0, BAND0 + grid.x*nw) of a packed B whose k-block
// stride is built from BNG groups, writing fp32 planes of N = grid.x*32*nw
// columns (scale_a == nullptr).  Always EDGE: the planes cover only real rows.
// Grid (tail_groups, split), block 64*nw.
extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_tail(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM, int BNG,
    int BAND0) {
  gemm_128_bf16_t2<true>(A, B, C, scale_a, scale_b, M, N, K, PM, BNG, BAND0);
}

// ---------------------------------------------------------------------------
// (dr) The (dp)/(dq) composition on the 128-row tile: the main launch's first
// `tiles_ * S` CTAs also run one (tile, slice) chunk of the leftover bands into
// fp32 planes, then the eight CTAs of a tile rendezvous on a per-tile counter
// and reduce that tile's octets between them -- so the tail launch and the
// ksum launch both disappear.  The chunk is the shipped tail instantiation
// (`<true, true>`: always EDGE, scale_a == nullptr, raw partials) with its
// indices passed in; the reduce is ksum_bf16_tail_kernel's arithmetic, which
// applies **no** scale multiply (that kernel takes no scales at all), so the
// bf16 cast here is `(bfloat16_t)sum` and not the 192-row form's
// `(sum * sa) * sb`.
//
// The device globals are 128-specific names on purpose: this is a second
// translation unit, and a duplicate `g_grp_cnt` would either collide or be
// merged with the 192-row tile's counter.
__device__ unsigned g_grp128_cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
__device__ unsigned g_grp128_gen[8] = {0, 0, 0, 0, 0, 0, 0, 0};

__device__ __forceinline__ void grp128_barrier(int tile, unsigned ngrp) {
  __threadfence();                       // release: this CTA's plane stores
  __syncthreads();
  if ((int)threadIdx.x == 0) {
    const unsigned g0 = *(volatile unsigned*)&g_grp128_gen[tile];
    const unsigned old = atomicAdd(&g_grp128_cnt[tile], 1u);
    if (old + 1u == ngrp) {
      g_grp128_cnt[tile] = 0u;
      __threadfence();
      atomicAdd(&g_grp128_gen[tile], 1u);
    } else {
      while (*(volatile unsigned*)&g_grp128_gen[tile] == g0) {
        asm volatile("s_sleep 64" ::: "memory");
      }
    }
  }
  __syncthreads();
  __threadfence();                       // acquire: the reads follow the release
}

__device__ __forceinline__ void grp128_reduce_tile(
    const float* __restrict__ Pf, bfloat16_t* __restrict__ C, int M, int N,
    int TN, int S, int tile, int rank, int tw) {
  const int tw_cols = 32 * (tw >> 6);               // this tile's column width
  const int orow = tw_cols >> 3;                    // octets per row of the tile
  const int oct = M * orow;
  const int nthreads = S * tw;                      // the group's threads
  const int l = rank * tw + (int)threadIdx.x;
  bfloat16_t* const Cw = C + (N - TN);
  const unsigned long plane = (unsigned long)M * (unsigned long)TN;
  for (int o = l; o < oct; o += nthreads) {
    const int m = o / orow;
    const int j = o - m * orow;
    const int ncol = tile * tw_cols + j * 8;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = a0;
    const unsigned long off = (unsigned long)m * (unsigned long)TN + ncol;
    for (int s = 0; s < S; ++s) {
      const float4 v0 = *(const float4*)(Pf + (unsigned long)s * plane + off);
      const float4 v1 = *(const float4*)(Pf + (unsigned long)s * plane + off + 4);
      a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
      a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
    }
    uint4 out;
    ((bfloat16_t*)(&(out.x)))[0] = (bfloat16_t)(a0.x);
    ((bfloat16_t*)(&(out.x)))[1] = (bfloat16_t)(a0.y);
    ((bfloat16_t*)(&(out.y)))[0] = (bfloat16_t)(a0.z);
    ((bfloat16_t*)(&(out.y)))[1] = (bfloat16_t)(a0.w);
    ((bfloat16_t*)(&(out.z)))[0] = (bfloat16_t)(a1.x);
    ((bfloat16_t*)(&(out.z)))[1] = (bfloat16_t)(a1.y);
    ((bfloat16_t*)(&(out.w)))[0] = (bfloat16_t)(a1.z);
    ((bfloat16_t*)(&(out.w)))[1] = (bfloat16_t)(a1.w);
    *(uint4*)(Cw + (unsigned long)m * (unsigned long)N + ncol) = out;
  }
}

#define FOLD128_GRP(name, EDGE)                                                \
  extern "C" __global__ void __launch_bounds__(512, 2) name(                   \
      bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,                  \
      bfloat16_t* __restrict__ C, float* __restrict__ scale_a,                 \
      float* __restrict__ scale_b, int M, int N, int K, int PM, int BNG,       \
      int BAND0, int TN, int TS, float* __restrict__ PF) {                     \
    gemm_128_bf16<EDGE, false>(A, B, C, scale_a, scale_b, M, N, K, PM);        \
    const int tiles_ = TN / (32 * (int)(blockDim.x >> 6));                     \
    const int tc = (int)blockIdx.x;                                            \
    if (tc < tiles_ * TS) {                                                    \
      __syncthreads();                                                         \
      gemm_128_bf16_t2<true>(A, B, (bfloat16_t*)PF, (float*)nullptr,          \
                             (float*)nullptr, M, TN, K, PM, BNG, BAND0,        \
                             tc % tiles_, tc / tiles_, TS);                    \
      const int tile = tc % tiles_;                                            \
      grp128_barrier(tile, (unsigned)TS);                                      \
      grp128_reduce_tile(PF, C, M, N, TN, TS, tile, tc / tiles_,               \
                         (int)blockDim.x);                                     \
    }                                                                          \
  }

// EDGE = M < 128 (the shipped main launch's own edge form), base = M == 128.
// The chunk is `<true, true>` in both, because the shipped tail symbol is.
FOLD128_GRP(gemm_kernel_128_bf16_foldg, false)
FOLD128_GRP(gemm_kernel_128_bf16_foldeg, true)

// ---------------------------------------------------------------------------
// Intra-CTA 2-way K split ("ks2"): 128-column bands, no planes, no ksum.
//
// The 128-row tile prices B once (that is why it is 128 rows), but a
// 256-column band only makes N/256 CTAs: 64 at 16384x5120 (one per CU, ~72% of
// the stream) and 56 at 14336x5120.  The shipped answer is a cross-CTA
// split-K, and its fp32 planes cost a write *and* a ksum read of M*N*4 per
// slice plus a separate launch: 21.2 MB and 16.3 us at 16384x5120, which is
// the entire deficit against the library kernel on that cell.
//
// ks2 halves the band to 128 columns -- doubling the CTA count to 128 / 112
// with no split at all -- and moves the K split *inside* the CTA: waves 0-3
// take k-blocks [0, nk/2) on bands 4b..4b+3, waves 4-7 take [nk/2, nk).  The
// two partials are summed in LDS at the end of the CTA, 16 KB per band.  No
// byte leaves the CTA, so there is no plane, no ksum and no cross-CTA tail,
// and the sum is over the same two K halves in the same order as ksum's slice
// 0 then slice 1 -- bit-identical output.
//
// LDS: four A stages (4 x 8 KB = 32 KB) instead of two, because the halves
// stage different k-blocks; the reduce overlays them once the loop is done.
// 32 KB per CTA is what two resident CTAs can hold (a CU has 64 KB).
//
// Runtime shape: M <= 128 (PM = 128), K % 128 == 0 (even k-block-pair count),
// N % 128 == 0, M * N < 2^31.
template <bool EDGE>
__device__ __forceinline__ void gemm_128_bf16_ks2(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K, int PM) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* A_s = ((void*)((char*)buf_dyn_shmem + 0));   // 4 stages x 8 KB
  float C_l[64];
  bfloat16_t As0[16];
  bfloat16_t As1[16];
  bfloat16_t As2[16];
  bfloat16_t B_l[32];

  const int lane = (int)(threadIdx.x & 63);
  const int wv = (int)(threadIdx.x >> 6);   // 0..7
  const int khalf = wv >> 2;                // which K half: 0 = [0,nk/2), 1 = rest
  const int wq = wv & 3;                    // 32-column band inside the CTA
  const int band = (int)blockIdx.x * 4 + wq;
  const int a_kb = (PM >> 1) * 128;
  const int32x4_t resA = tl::make_wave_buffer_resource(
      (const void*)A, (unsigned)(2ul * (unsigned long)PM * (unsigned long)K));
  constexpr bool SLC = false;   // unused by ks2: no B hint on this route
  // A copy: one 1 KB run per wave pass; four waves per K half, so each takes two
  // of the eight runs a 128-row k-block has.
  const int runs = PM >> 4;
  const int runs_begin = (wq * runs) >> 2;
  const int runs_end = ((wq + 1) * runs) >> 2;
  const int cbase = runs_begin * 64 + lane;
  const unsigned a_lds_s =
      (unsigned)__builtin_amdgcn_readfirstlane((unsigned long)(uintptr_t)A_s);
  const int b_ng = (N + 255) >> 8;
  const bfloat16_t* const B_wave = B + (unsigned long)(band >> 3) * 8192u
                                     + (unsigned long)(band & 7) * 1024u;
  const int32x4_t resB = tl::make_wave_buffer_resource((const void*)B_wave);
  const int b_lane_off = lane * 32;
  const int mb = 0;                         // one M tile per CTA
  const int nb = (int)blockIdx.x * 128;     // this CTA's 128 columns

  const int astg = khalf * 2;   // first A stage of this khalf

#define COPY_K2(kb, ST)                                                        \
  {                                                                            \
    const unsigned m0_ = a_lds_s + (unsigned)(astg + (ST)) * 8192u;                \
    for (int r_ = runs_begin; r_ < runs_end; ++r_) {                           \
      DEC_G2L(resA, (kb) * a_kb + (cbase + (r_ - runs_begin) * 64) * 16,        \
              m0_ + (unsigned)(r_ * 1024));                                    \
    }                                                                          \
  }

#define BODY2(ST, NX, k, LAST)                                                 \
  {                                                                            \
    if (!(LAST)) {                                                             \
      COPY_K2((k) + 1, NX);                                                    \
      BF_BLOAD((k) + 1, NX);                                                   \
    }                                                                          \
    RD_A(0, As0, astg + (ST));                                                    \
    RD_A(1, As1, astg + (ST));                                                    \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(0, As0, ST);                                                       \
    RD_A(2, As2, astg + (ST));                                                    \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(1, As1, ST);                                                       \
    RD_A(3, As0, astg + (ST));                                                    \
    asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");                         \
    SQ_MMAC(2, As2, ST);                                                       \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                         \
    SQ_MMAC(3, As0, ST);                                                       \
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                           \
    __syncthreads();                                                           \
  }

  DEC_INIT_C(C_l, 16);
  const int nk = K >> 6;          // k-block pairs per CTA
  const int kh = nk >> 1;         // per K half; K % 128 == 0 makes this exact
  const int kk0 = khalf * kh;
  const int kk1 = kk0 + kh;

  if (PM >= 128 && kh > 0) {
    COPY_K2(kk0 * 2, 0);
    BF_BLOAD(kk0 * 2, 0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

#pragma unroll 1
    for (int kk = kk0; kk < kk1; ++kk) {
      const int k = kk * 2;
      BODY2(0, 1, k, false)
      BODY2(1, 0, k + 1, kk == kk1 - 1)
    }
  }

  // Sum the two halves.  The `khalf == 1` wave of a band hands its 64 f32 per
  // lane to LDS; the `khalf == 0` wave adds them and keeps the result.  Two
  // bands per pass (2 x 16 KB) is the 32 KB the A stages occupy, which are
  // dead now: the last BODY ends with a syncthreads and no read outstanding.
  {
    TL_LDS_ADDR float4* const red =
        (TL_LDS_ADDR float4*)(reinterpret_cast<float*>(A_s));
    float4* const mine = (float4*)C_l;
    const int off = (wq & 1) * 1024 + lane * 16;   // 16 float4 = 64 f32/lane
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    for (int pass = 0; pass < 2; ++pass) {
      __syncthreads();
      if (khalf == 1 && (wq >> 1) == pass) {
#pragma unroll
        for (int i = 0; i < 16; ++i) red[off + i] = mine[i];
      }
      __syncthreads();
      if (khalf == 0 && (wq >> 1) == pass) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float4 v = red[off + i];
          mine[i].x += v.x;
          mine[i].y += v.y;
          mine[i].z += v.z;
          mine[i].w += v.w;
        }
      }
    }
    __syncthreads();
  }
  // Only the khalf == 0 waves store; `wq` is the wave's band index, so the
  // epilogue's column arithmetic is the shipped one at nw = 4.
  if (khalf == 0)
    dec_epilogue<16, EDGE>(C_l, A_s, C, scale_a, scale_b, M, N, lane, wq, nb,
                           mb);

#undef COPY_K2
#undef BODY2
}

extern "C" __global__ void __launch_bounds__(512, 2) gemm_kernel_128_bf16_ks2(
    bfloat16_t* __restrict__ A, bfloat16_t* __restrict__ B,
    bfloat16_t* __restrict__ C, float* __restrict__ scale_a,
    float* __restrict__ scale_b, int M, int N, int K) {
  gemm_128_bf16_ks2<false>(A, B, C, scale_a, scale_b, M, N, K, M);
}
extern "C" __global__ void __launch_bounds__(512, 2)
    gemm_kernel_128_bf16_ks2_edge(bfloat16_t* __restrict__ A,
                                  bfloat16_t* __restrict__ B,
                                  bfloat16_t* __restrict__ C,
                                  float* __restrict__ scale_a,
                                  float* __restrict__ scale_b, int M, int N,
                                  int K, int PM) {
  gemm_128_bf16_ks2<true>(A, B, C, scale_a, scale_b, M, N, K, PM);
}
