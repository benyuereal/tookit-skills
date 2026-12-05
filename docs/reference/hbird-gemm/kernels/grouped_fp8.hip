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
#include "../../kernels/decode_common.cuh"

// fp8 grouped (MoE) expert GEMM -- one CTA per (expert, 256-column band).
//
// What this file is for
// ---------------------
// A sparse MoE layer is G small GEMMs C_e = A_e @ B_e^T sharing no operands:
// A_e is the rows routed to expert e (mean 1.4 rows per expert at 32 tokens,
// 3.2 at 128) and B_e is e's own weight matrix.  The dense decode kernels in
// ../kernels answer that shape as G separate launches, which costs one B read
// per launch *plus* a fixed ~13-15 us per call (A pack + split planes + ksum),
// so the production path spends 276 ms/step on DeepSeek-V4-Flash's expert
// GEMMs at 32 tokens against an 81 ms HBM roofline.  This kernel reads every
// expert's B exactly once, in one launch, with no pack and no planes.
//
// Why it is safe to read A straight out of the route-major buffer
// --------------------------------------------------------------
// The dense kernels stage A through LDS in a packed, row-pair-rotated layout,
// which needs a pack pass (pack_kernel / pack_pad_kernel).  Here the tile is
// 16 rows and the true M_e is ~1.4, so A is 0.5-2% of the bytes in flight: the
// pack pass would cost more than the A traffic it saves.  The fused-A read of
// decode16_fp8.hip is reused verbatim (one 16 B chunk per lane per 64-wide
// k-block, per-lane base = (offs[e] + row) * K + rotated_chunk * 16), and rows
// past M_e point one row past the resource extent, where buffer_load returns
// the zeros the padded tile needs.  The 64 B-per-row granularity this costs is
// invisible at this A:B ratio.
//
// B must still be packed (packb_ilv_kernel order): fragment-order B is what
// turns each lane's 32 B per k-block into two 16 B coalesced loads.  Weights
// are static, so the pack is paid once at load time; the shipped layout is
// reused as-is, one self-contained packb_ilv image per expert at
// Bp + e * padN * K (that product is exactly the packed extent of an N x K
// weight, because packb_ilv interleaves k-blocks across 256-column groups).
//
// Wave split: NW waves per CTA (compile-time), each owning a disjoint
// 32-column band, so a CTA covers 32*NW columns and B never touches LDS.  The
// A stage (2 x 1 KB) is shared by all waves and filled by wave 0 only (one
// 16 B chunk per lane), because a per-wave copy would multiply the padded A
// read by NW.
//
// NW = 2 ships.  NW = 8 would make the CTA's per-k-block B read one contiguous
// 16 KB burst (a full packb_ilv 256-column group), and it is 6% SLOWER: at
// 32 tokens, gate 2048x4096 705 us at nw=8 vs 659 at nw=2, down 4096x2048 600
// vs 582 (ABBA, one window, card 4).  What covers HBM latency here is CTA
// count (134 experts x 64 bands at nw=2), not burst width -- 8 waves per CTA
// spends 4x the CTAs to buy a burst the memory system was already coalescing.
// nw=1 measures within 1% of nw=2 and is kept as the narrow fallback.
//
// Accumulation, scales and the store are the shipped decode epilogue
// (dec_epilogue in decode_common.cuh): per-route scale_a, per-channel
// scale_b, bf16 through a wave-private 2 KB LDS slab.  EDGE is always true
// here -- the tile is 16 rows and M_e is almost never 16.
//
// Signature note: blockIdx.y is the expert and blockIdx.x the band group, so
// DEC_K_RANGE (which reads blockIdx.y as a split-K slice) is not used; K is
// consumed whole and there is no split (K = 2048/4096 per expert is far more
// parallel work than the grid needs).

typedef tl::sequence<16, 64> SQ_MK;    // full LDS A stage shape
typedef tl::sequence<16, 64> SQ_Q;     // one sub-quarter = 1 m-frag = 4 dwords
typedef tl::sequence<16, 64> SQ_TILE;

// One 16x64 trans LDS read per k-block (1 m-frag = 4 dwords).
#define RD_A(q, buf, ST)                                                       \
  tl::mls::ds_read_format_tensor_a<SQ_MK, SQ_Q, SQ_TILE, 1, 8, 1, tl::fp8_t, 1, \
                                   true, tl::hcu_target_enum::gfx938>(          \
      (&(((fp8_e4_t*)A_s)[(ST) * 1024])), (&((buf)[0])), 0, (q) * 32, 0)

// 4 mmacs: 1 m-frag x 2 n-frags x 2 ki.
#define SQ_MMAC(sq, buf, SLOT)                                                 \
  _Pragma("unroll") for (int ki = 0; ki < 2; ++ki)                             \
      _Pragma("unroll") for (int j = 0; j < 2; ++j)                            \
          ((float32x4*)C_l)[(sq) * 2 + j] =                                    \
              __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(                 \
                  *((const int32x2*)(buf) + ki),                               \
                  *((const int32x2*)(B_l) + (ki * 2 + j) + (SLOT) * 4),        \
                  ((float32x4*)C_l)[(sq) * 2 + j], 1, 0);

#define BODY(ST, NX, k, LAST)                                                  \
  {                                                                            \
    if (!(LAST)) {                                                             \
      COPY_K((k) + 1, NX);                                                     \
      DEC_BLOAD((k) + 1, NX);                                                  \
    }                                                                          \
    RD_A(0, As0, ST);                                                          \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                          \
    SQ_MMAC(0, As0, ST);                                                       \
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");                           \
    __syncthreads();                                                           \
  }

// A cannot be `const fp8_e4_t*` in the fused path: make_wave_buffer_resource
// takes a void* and the shipped fused-A entry (decode16) has the same shape.
template <int NW>
__device__ __forceinline__ void gemm_grouped(
    fp8_e4_t* __restrict__ A,        // route-major rows, (route, K) fp8
    fp8_e4_t* __restrict__ Bp,       // per-expert packb_ilv images, padN*K each
    bfloat16_t* __restrict__ C,      // route-major rows, (route, N) bf16
    const float* __restrict__ scale_a,        // per route row
    const float* __restrict__ scale_b,        // per expert per channel, G*N
    const int* __restrict__ counts,  // M_e per expert, G
    const int* __restrict__ offs,    // first route row of expert e, G
    int N, int K) {
  const int e = (int)blockIdx.y;
  const int Me = counts[e];
  if (Me == 0) return;   // expert not hit this step: whole CTA is empty

  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* A_s = ((void*)((char*)buf_dyn_shmem + 0));   // 2 stages x 1 KB
  float C_l[8];            // 1 m-frag x 2 n-frags
  fp8_e4_t As0[16];        // one 4-dword read buffer (tile is one sub-quarter)
  fp8_e4_t B_l[64];        // 2 stages x 4 runs x 8 B

  const int lane = (int)(threadIdx.x & 63);
  const int wv = (int)(threadIdx.x >> 6);          // wave index
  const int band = (int)blockIdx.x * NW + wv;      // global 32-column band
  const int padN = (N + 255) & ~255;

  // Fused-A source: route rows of expert e are contiguous, so tile row a_row
  // of m-tile mt maps to route offs[e] + mt*16 + a_row.  Rows past M_e point
  // at the first byte past the expert's rows, which is the resource extent:
  // buffer_load returns the zeros the padded tile needs (decode16_fp8.hip,
  // same trick).
  const int a_row0 = 2 * (lane >> 3) + ((lane & 7) >> 2);
  const int a_chunk = ((((lane & 7) & 3) - ((lane >> 3) & 7)) + 4) & 3;
  const int e_off = offs[e];
  const int32x4_t resA = tl::make_wave_buffer_resource(
      (const void*)A, (unsigned)((unsigned long)(e_off + Me) * (unsigned long)K));
  // Stage fill: the whole 1 KB stage is 64 lanes x 16 B, so one wave fills it.
  fp8_e4_t* const a_lds = (fp8_e4_t*)A_s;
  const unsigned a_lds_s = (unsigned)__builtin_amdgcn_readfirstlane((unsigned long)(uintptr_t)a_lds);

  // B: this expert's own packb_ilv image; band selects the 2 KB slice per
  // k-block inside it, exactly as the dense decode kernels index a shared
  // weight.
  const int b_ng = padN >> 8;                      // 256-column groups
  const fp8_e4_t* const B_wave = Bp + (unsigned long)e * (unsigned long)padN * (unsigned long)K
                                    + (unsigned long)(band >> 3) * 16384u
                                    + (unsigned long)(band & 7) * 2048u;
  const int32x4_t resB = tl::make_wave_buffer_resource((const void*)B_wave);
  const int b_lane_off = lane * 32;
  const int nb = (int)blockIdx.x * 32 * NW;   // CTA's n base; the wave adds wv*32

#define COPY_K(kb, ST)                                                         \
  {                                                                            \
    if (wv == 0) {                                                             \
      const unsigned m0_ = a_lds_s + (ST) * 1024u;                             \
      DEC_G2L(resA, a_off0 + (kb) * 64, m0_);                                  \
    }                                                                          \
  }

  // Scales and store: route-major C and scale_a slice of expert e.
  bfloat16_t* const C_e = C + (unsigned long)e_off * (unsigned long)N;
  const float* const sa_e = scale_a + e_off;
  const float* const sb_e = scale_b + (unsigned long)e * (unsigned long)N;
  const int nk = K >> 7;   // pairs of 64-wide k-blocks

  // One 16-row m-tile per iteration.  At 32-128 tokens M_e is 1-8, so this
  // runs once and B is read once; a prefill step with M_e > 16 re-reads B per
  // 16 rows, which is *correct but not the prefill shape* -- that regime wants
  // a taller tile (the dense prefill kernels' 256 rows), and is left to a
  // separate tile height rather than being silently half-optimised here.
#pragma unroll 1
  for (int mt = 0; mt < Me; mt += 16) {
    const int mrow = mt + a_row0;                 // row within this expert
    const int a_off0 = (mrow < Me) ? ((e_off + mrow) * K + a_chunk * 16)
                                   : ((e_off + Me) * K);
    DEC_INIT_C(C_l, 2);

    // prologue: stage 0 <- block 0, B slot 0 <- block 0
    COPY_K(0, 0);
    DEC_BLOAD(0, 0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

#pragma unroll 1
    for (int kk = 0; kk < nk; ++kk) {
      const int k = kk * 2;
      BODY(0, 1, k, false)
      BODY(1, 0, k + 1, kk == nk - 1)
    }

    // The epilogue's wave-private LDS slab starts at A_s + wv*2048, i.e. it
    // overlaps the shared A stages for wv = 0/1, so the next m-tile's copy
    // must wait for every wave to finish reading back.
    dec_epilogue<2, true>(C_l, A_s, C_e + (unsigned long)mt * N, sa_e + mt,
                          sb_e, Me - mt, N, lane, wv, nb, 0, 0);
    if (mt + 16 < Me) __syncthreads();   // only when another tile follows
  }
}

#define GROUPED_ENTRY(NW, CTAS)                                                \
  extern "C" __global__ void __launch_bounds__(64 * NW, CTAS)                   \
      gemm_grouped_##NW(fp8_e4_t* __restrict__ A, fp8_e4_t* __restrict__ Bp,   \
                        bfloat16_t* __restrict__ C,                             \
                        const float* __restrict__ scale_a,                      \
                        const float* __restrict__ scale_b,                      \
                        const int* __restrict__ counts,                         \
                        const int* __restrict__ offs, int N, int K) {           \
    gemm_grouped<NW>(A, Bp, C, scale_a, scale_b, counts, offs, N, K);           \
  }

// Occupancy: 2 KB of LDS per wave (the epilogue slab; the two 1 KB A stages
// fit inside it) and a ~60 VGPR body, so the narrow bands are limited by CTA
// slots, not resources.  All four widths stay compiled in so a shape or a card
// can re-measure the band instead of inheriting this one.
GROUPED_ENTRY(1, 16)
GROUPED_ENTRY(2, 8)
GROUPED_ENTRY(4, 4)
GROUPED_ENTRY(8, 2)
