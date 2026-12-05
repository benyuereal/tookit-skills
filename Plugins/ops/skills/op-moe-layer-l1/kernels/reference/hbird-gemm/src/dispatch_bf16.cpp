// Host-side dispatch for the bf16 decode GEMM microkernel.  Compiled into the
// same module as decode{32,64,128}_bf16.hip / glue_bf16.hip, so it launches the
// kernels directly; there is no dlsym and no Python in the path.
//
// One entry point, one shape guard, one symbol choice:
//
//   hcu_bf16_gemm(A, B, C, sa, sb, wsA, wsB, wsP, M, N, K, flags, stream)
//
//     A       (M, K) bf16 row-major      } the packed layouts are an internal
//     B       (N, K) bf16 row-major      } detail: the caller never sees them
//             or (K, N) with HCU_BF16_B_NT, which is how vLLM-HCU stores an
//             unquantized weight; the pack gathers the fragments instead
//     C       (M, N) bf16 row-major
//     sa      (M) f32, all ones          } the tiles' epilogue always applies a
//     sb      (N) f32, all ones          } scale; unquantized bf16 has none
//     wsA     pad_m*K bf16: packed A (per call)               [PRE_A skips it]
//     wsB     pad_n*K bf16: packed B (per weight, cached)     [PRE_B skips it]
//             pad_n = (N+255)&~255, because the B pack reserves whole
//             256-column groups.  M <= 128: pad_m is the decode tile (32/64/
//             128) and the padded rows are zero.  M > 128: pad_m =
//             (M+255)&~255, the prefill kernel's whole 256-row M tiles.
//     wsP     split*M*N floats: the fp32 partial planes of the split-K path.
//             Only touched when the plan picks split > 1; pass null otherwise.
//
// The scale vectors are not an artifact of this entry point: every bf16 tile is
// the fp8 tile's twin down to the epilogue, whose first branch is
// `scale_a == nullptr` and means "this CTA is one split-K slice, write raw
// fp32 planes".  Passing null for the unsplit path would take that branch and
// write planes into C, so unquantized callers pass ones (hbird_ops caches a
// device ones vector) and the multiply becomes an identity.
//
// Plan.  The tile ladder is 32 / 64 / 128 rows, and M <= 32 / 64 / 128 runs as
// that tile with A rows M..pad_m-1 packed as zero and the tile's EDGE
// instantiation (its store predicates on the true M).  A taller tile costs only
// padded mmacs, never extra weight bytes, and the weight stream is the bill.
//
// Prefill (M > 192).  Above the decode ladder the entry routes to a
// runtime-shaped prefill kernel, 8 waves, 2 CTAs/CU, one launch of
// ceil(N/256) x (pad_m/tile) CTAs over the same 256-column group.  There are
// two tile heights: 256 rows (kernels/prefill_bf16.hip) and, whenever the
// 256-row grid would be <= 160 CTAs, 128 rows (kernels/prefill128_bf16.hip) --
// at mid M the tall grid is too thin to fill the machine and the short one is
// 8-18% faster (docs/measurements/bf16_prefill.md segment A).  The short height can
// additionally split K, which is what a grid of 40-80 CTAs needs to fill 128
// resident slots (BF16_PREFILL_MAX_SPLIT).  All of them read the same two
// packed layouts as the decode tiles -- pack_pad_kernel_bf16's A and the
// shared packed B -- so the dispatcher only has to satisfy the shape guard; no
// new pack exists and PRE_A / PRE_B / B_NT keep their meaning.  The exact
// 8192^3 cell still goes to the shape-locked gemm_kernel_8192_bf16 (the 284 TF
// reference cell).
//
// Tall band (128 < M <= 192).  The 192-row decode tile
// (kernels/decode192_bf16.hip) serves this band and is tried first: one 192-row
// tile reads the weight stream once, where the 256-row prefill tile pays a
// padded second half-tile of mmacs for nothing.  Its plan comes from a measured
// rule table (docs/measurements/bf16_decode_band.md segment C §5-§7) and falls through to
// the prefill route -- never to a refusal -- when its own guard refuses the
// shape (K % 64 != 0, N % 32 != 0, or no split the workspace can hold).  A
// refused M has no correct fallback once the unpacked weight is gone (the
// caller would matmul the packed bytes), so every M above 128 must land on one
// of the two routes.
//
// Prefill shape guard (hcu_bf16_gemm_guard, M > 128):
//   0 / -1 only.  Legal iff
//     K % 32 == 0   the shared packed layouts are 32-k-block granular (their
//                   packs stop at K/32 blocks, so a sub-32 K tail would be
//                   missing from both operands -- refused, not mis-computed);
//     N % 8 == 0    the epilogue's store unit is 8 bf16 = 16 B;
//     M <= 8192     the prefill grid's y (pad_m/256) stays far inside the
//                   grid limit and the 27B layer shapes stop there;
//     pad_m*K*2 and pad_n*K*2 < 4 GiB (32-bit buffer-resource offsets);
//     M*N*2 < 4 GiB (the C store offset is 32-bit too; the widest real cell,
//                   lm_head at M = 8192, N = 248320, needs 4.068 GB and fits);
//     pad_m*K*2 < 1 GiB, the shared workspace cap stated below.
//   The column/row edge is handled inside the kernel: stores predicate on the
//   true m < M and n < N, and pack_pad_kernel_bf16 zero-fills the A rows past
//   M, so padded rows contribute exactly zero and never touch C.  pack_m and
//   pack_n still cover whole 256 tiles/groups, which is what the two packed
//   layouts require.
//
// Prefill workspace (one shared max-size buffer across every prefill shape):
//   wsA  pad_m*K*2 bytes, the only buffer the prefill route writes.  Largest
//        served value = 8192 * 17408 * 2 = 285,212,672 B (272 MiB: M = 8192,
//        K = 17408, the longest K in the 27B layer set); lm_head (8192 x 5120)
//        needs 83,886,080 B.  pad_m = ceil(M/256)*256, so an M just over a
//        tile boundary reserves the next whole tile.
//   wsP  split*M*N floats, the fp32 partial planes of the split-K path.  The
//        prefill route writes them only when its half-height grid is short of
//        a CTA round or two (BF16_PREFILL_MAX_SPLIT): the request is then
//        4 * M * N * 4 B, 40 MiB at the worst 27B cell, and the cap is
//        BF16_PREFILL_PLANES_BYTES = 48 MiB.  Every other prefill call passes
//        split = 1 and never touches it, so at the widest shape
//        (M = 8192, N = 248320, which is nowhere near a thin grid) wsA + wsP
//        stays 272 MiB of the 1 GiB budget.
//
// nw (waves per CTA, 32 columns each) and split-K come from a measured rule
// table (docs/measurements/bf16_decode_band.md segment A §3, card 6, this .so), with a
// generic rule for shapes not in it.  The generic rule fills the machine to the
// measured saturation point -- 2 resident CTAs per CU, i.e. 128 CTAs -- and
// then stops, because split-K buys parallelism with fp32 plane traffic
// (2*s*M*N*4 bytes) and moving more partial traffic than the payload is a loss
// measured on every shape in the ledger.
//
// Guard (hcu_bf16_gemm_guard returns the same code without launching):
//   0        legal and worth running
//   -1       outside what these tiles can do -> the caller must fall back
//   -2       legal but the grid is thinner than one resident round (64 CTAs):
//            the fallback is the better call.  HCU_BF16_FORCE overrides it.
//
// Two-launch grid (HCU_BF16_TWO_LAUNCH, ledger §2).  The x grid of a 128-row
// plan is quantised by residency: 136 CTAs run 1222 GB/s, 128 run 1658, so a
// plan whose `tiles` is not a multiple of 64 leaves most of a round idle.  The
// launch is split into whole 64-CTA rounds over `tiles - r` groups plus a tail
// of the last `r` groups, split-K'd to exactly one round (64/r slices).  The
// tail reads its groups straight out of the same packed B (`gemm_kernel_128_
// bf16_tail`, BNG = the full group count, BAND0 = the main launch's band
// count), so no weight byte is packed twice; only its fp32 planes are new, and
// `hcu_bf16_gemm_tail_plan` reports the size so the caller can size wsP.
#include <hip/hip_runtime.h>
#include <cstdint>

extern "C" __global__ void pack_kernel_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void packb_kernel_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void packb_nt_kernel_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void pack_pad_kernel_bf16(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void ksum_bf16_kernel(void*, void*, int, int, int);
extern "C" __global__ void ksum_bf16_tail_kernel(void*, void*, int, int, int, int);
extern "C" __global__ void gemm_kernel_32_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_32_bf16_edge(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_64_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_64_bf16_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_slc(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_slc_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_ks2(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_ks2_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_p2(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_p2_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_128_bf16_tail(void*, void*, void*, float*, float*, int, int, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_edge(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_tail(void*, void*, void*, float*, float*, int, int, int, int, int, int);
// The live-row forms of the same two symbols (144 / 160 / 176 padded rows);
// see the NM comment in kernels/decode192_bf16.hip and ledger section 16.
extern "C" __global__ void gemm_kernel_192_bf16_edge144(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_edge160(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_edge176(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_tail144(void*, void*, void*, float*, float*, int, int, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_tail160(void*, void*, void*, float*, float*, int, int, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_tail176(void*, void*, void*, float*, float*, int, int, int, int, int, int);
extern "C" __global__ void gemm_kernel_192_bf16_edge160_fused(void*, void*, void*, float*, float*, int, int, int, int, void*);
extern "C" __global__ void ksum_kernel_192(float*, void*, float*, float*, int, int, int, int);
// (dk) the folded composition: main tile + one tail chunk per CTA
extern "C" __global__ void gemm_kernel_192_bf16_fold160(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_192_bf16_fold160g(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_128_bf16_foldg(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_128_bf16_foldeg(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_192_bf16_fold144g(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_192_bf16_fold176g(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_192_bf16_fold192g(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
extern "C" __global__ void gemm_kernel_192_bf16_fold192eg(
    void*, void*, void*, float*, float*, int, int, int, int, int, int, int,
    int, void*);
static int set_max_dyn_lds(const void* fn);
extern "C" __global__ void gemm_kernel_8192_bf16(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill_nw4(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill_nw7(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill128_nw7(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill128_nw4(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill128(void*, void*, void*, float*, float*, int, int, int);
extern "C" __global__ void gemm_kernel_bf16_prefill128_split(void*, void*, void*, float*, float*, int, int, int, int);
extern "C" __global__ void packb_prefill_kernel_bf16(void*, void*, void*, float*, float*, int, int, int);

#define HCU_BF16_E_SHAPE  (-1)
#define HCU_BF16_E_GRID   (-2)
#define HCU_BF16_E_LAUNCH (-3)
#define HCU_BF16_PRE_A    1   // wsA already holds packed A
#define HCU_BF16_PRE_B    2   // wsB already holds packed B (weights cached)
#define HCU_BF16_FORCE    4   // run even when the guard says E_GRID
#define HCU_BF16_B_NT     8   // B is (K, N) row-major (vLLM-HCU's weight layout)
#define HCU_BF16_TWO_LAUNCH 16 // split the x grid into whole rounds + one tail

#define BF16_MAX_TILE 128
#define BF16_MAX_SPLIT 8
#define BF16_TARGET_CTAS 128        // 64 CU x 2 resident CTAs: HBM saturates here
#define BF16_MIN_PAIRS_PER_SPLIT 10 // K/64 k-block pairs per split, below which
                                    // the slice is too short to hide its own
                                    // pack + drain

// M ladder: 32 / 64 / 128 rows (decode), then the 192-row tile for
// 129..192 (docs/measurements/bf16_decode_band.md segment C), then the 256-row
// runtime-shaped prefill kernel above 192.  M > 128 must always have a route:
// once the caller's original weight is freed, a refused call falls back to a
// dense matmul on the *packed* bytes -- silent wrong results, not a slowdown.
// So a shape the 192-row tile's guard refuses falls through to the prefill
// route, which has the wider pack granularity, instead of being refused.
#ifndef BF16_TALL_TILE
#define BF16_TALL_TILE       192
#endif
// A-ring depth of the 192-row body (kernels/decode192_bf16.hip, section (af)):
// each stage is one 12288 B k-block of A, so the LDS request has to follow the
// same number.  2 is the shipped double buffer.
#ifndef BF16_192_STAGES
#define BF16_192_STAGES      2
#endif
// A-stage stride of that ring, in bytes.  0 = the 192-row stride the body has
// always used (BF16_TALL_TILE * 64 = 12288 B), which is what a shape with
// pad_m < 192 wastes: the copy only ever fills pad_m * 64 bytes of it.  1 =
// pad_m * 64, the tight stride, which is what makes a third stage fit inside
// the 32768 B 2-CTA/CU ceiling at pad_m <= 170 (160 -> 3 * 10240 = 30720).
#ifndef BF16_192_TIGHT_A
#define BF16_192_TIGHT_A    0
#endif
// Waves per CTA of the 192-row body (kernels/decode192_bf16.hip, section (aj)).
// It sets the tile width (32 * BF16_192_NW columns) and the CTA's thread count
// (64 * BF16_192_NW), so this file has to agree with the kernel: the override
// clamps below use it, and the launch uses 64 * nw threads.
#ifndef BF16_192_NW
#define BF16_192_NW         8
#endif
// Wave width of the tall tile.  0 = the per-shape rule (8 waves of 32 columns,
// the shipped 2-n-fragment form).  Any positive value <= 8 pins the wave count
// when the shape divides it (N % (32 * nw) == 0), which also pins the tile
// width to 32 * nw columns -- the only way to move the grid off N / 256 tiles.
// 4 = 4 waves of 64 columns, the 4-n-fragment form
// (kernels/decode160n4_bf16.hip), which halves the A-stage reads and lgkmcnt
// waits per mmac at the same 256-column tile; 7 = 64 bands of 224 columns,
// which turns qkv's N = 14336 into exactly 64 tiles and, at split 2, 128 CTAs.
#ifndef BF16_TALL_NW
#define BF16_TALL_NW         0
#endif
#define BF16_TALL_MIN_M      128   // ... and <= BF16_TALL_MAX_M
#define BF16_TALL_MAX_M      BF16_TALL_TILE
#define BF16_PREFILL_MIN_M   BF16_TALL_MAX_M   // prefill route: M > 192
#define BF16_PREFILL_MAX_M   8192
#define BF16_PREFILL_TILE    256
#define BF16_PREFILL_NW      8
#define BF16_PREFILL_LDS     32768
// The half-height prefill tile (kernels/prefill128_bf16.hip): same 256-column
// group, 128 rows, 8 KB A stages.  It doubles the prefill grid, which is worth
// 8-18% wherever the 256-row grid is <= BF16_PREFILL128_MAX_CTAS CTAs -- under
// the machine's 128 concurrent CTAs plus its tail -- and costs 7-13% above it.
// Measured, same window, bit-identical C: 160 CTAs at 8.8% better, 192 at 11%
// worse; see docs/measurements/bf16_prefill.md segment B §mid-M.  The A pack and
// the C store are the 256-row kernel's, so pad_m stays 256-granular and the
// guard is shared.
#define BF16_PREFILL128_TILE 128
#define BF16_PREFILL128_LDS  16384
#define BF16_PREFILL128_MAX_CTAS 160
// Split-K over that half-height grid (gemm_kernel_bf16_prefill128_split).
// Below one 128-CTA round the tile is latency-bound, not bandwidth-bound, so
// cutting k into S slices buys resident work at the price of S fp32 planes:
// measured -50% on `down` and -36% on `o_proj` at M = 256 (40 CTAs), -29/-11%
// at M = 512 (80 CTAs), -13% on `down` at M = 1024, nothing at 2.5 rounds and
// above.  The rule is the smallest power of two in {1, 2, 4} that reaches the
// target, retreating while a slice gets too short to fill the two-stage
// pipeline or the planes stop fitting.
//   target 160 CTAs  one 128-CTA round plus a quarter, the count the tile's
//                    own selection rule uses (BF16_PREFILL128_MAX_CTAS);
//   second rung      under 2.5 rounds there is still unused concurrency, but a
//                    further split only pays while a slice stays long: at
//                    M = 512/1024 a 136- or 272-k-block slice wins 9-13% and
//                    `o_proj`'s 48-96-block slice is a wash, while `q_proj`'s
//                    80-block slice loses 23% (bf16_prefill.md segment A Part 2).
//                    The gate is one more doubling while ctas*S < 320 and the
//                    doubled slice is still >= 128 k-blocks (4 k of K);
//   down exception   `down` (5120x17408) at pad_m = 256 is the one cell the
//                    rungs cannot fill: 40 CTAs, first rung stops at S = 4
//                    (its own 160-CTA target), and the long-slice test keeps
//                    the second rung out even though 544 k-blocks still leave
//                    68-block slices at S = 8.  S = 8 there is 320 CTAs and
//                    gains 3.7-4.3% (section (ad)); shape- and band-keyed,
//                    guarded like the rungs;
//   max 8            the cap.  Every cell is still bounded by the slices and
//                    the planes below, so raising it from 4 moved nothing in
//                    the 187-cell plan except `down` at pad_m = 256;
//   min 48 k-blocks  measured: 40-block slices lose their win to pipe fill
//                    (`q_proj` at M = 256, `in_qkv` at M = 1024), 48 does not;
//   planes 48 MiB    the rule's worst case is ~4 planes x the 128-row band
//                    grid, i.e. ~40 MiB, so this is a bound, not a budget.
// Overridable only so a build can sweep a higher cap without editing the
// default (docs/w12/records/2026-11-m160.md (ad)); the value below is the
// shipping one.
#ifndef BF16_PREFILL_MAX_SPLIT
#define BF16_PREFILL_MAX_SPLIT  8
#endif
#define BF16_PREFILL_SPLIT_TARGET_CTAS 160
#define BF16_PREFILL_SPLIT_TARGET_CTAS2 320
#define BF16_PREFILL_LONG_SLICE_KBLOCKS 128
#define BF16_PREFILL_MIN_KBLOCKS 48
#define BF16_PREFILL_PLANES_BYTES (48ull << 20)
#define BF16_MAX_PACKED_BYTES 0xffffffffull  // buffer_resource num_records
#define BF16_PREFILL_WS_BYTES (1ull << 30)   // shared workspace cap (one buffer)

struct bf_plan {
  int tm, nw, lds, tiles, split, pad_m, pad_n, p2;
  int tm128;   // prefill route only: launch the 128-row symbol (tm stays 256)
  int ks2;     // 128-row tile only: intra-CTA 2-way K split (128-column bands,
               // no planes, no ksum -- kernels/decode128_bf16.hip)
  int rs64;    // row split: a 65..128-row call as two 64-row tiles over the
               // same bands (blockIdx.z), full K, no planes, no ksum
  int slc;     // 128-row tile only: evict-first (slc) B loads -- a cache hint,
               // bit-identical output (kernels/decode128_bf16.hip)
};

// Measured optima, M = 128, nw and split as delivered in
// docs/measurements/bf16_decode_band.md segment A §3.  M < 128 uses the same row: the
// grid it selects is identical, only the padded rows in the tile change.
struct bf_rule {
  int N, K, nw, split;
};

static const bf_rule k_bf_rules[] = {
    {34816, 5120, 8, 1},    // gate+up   (two-launch measured better: §2)
    {17408, 5120, 4, 1},    // gate+up half
    {5120, 17408, 8, 6},    // down, N narrow and K long: 20 tiles, so the
                            // split is what fills the machine (swept 18
                            // nw x split points: 8/6 = 139.9 us, 0.755 of
                            // the 1687 GB/s denominator; 4/4, the generic
                            // rule's choice, is 153.5)
    {5120, 6144, 8, 3},     // o_proj    (depth-2 prefetch; see bf_p2_for)
    {12288, 5120, 4, 2},    // q_proj
    {10240, 5120, 8, 3},    // lin.in_qkv
    {6144, 5120, 4, 4},     // lin.in_z
    {1024, 5120, 2, 8},     // k/v
    {248320, 5120, 8, 1},   // lm_head   (two-launch measured better: §2)
};

static const bf_rule* bf_rule_for(int N, int K) {
  for (unsigned i = 0; i < sizeof(k_bf_rules) / sizeof(k_bf_rules[0]); ++i)
    if (k_bf_rules[i].N == N && k_bf_rules[i].K == K) return &k_bf_rules[i];
  return nullptr;
}

// Measured optima, M = 192, from docs/measurements/bf16_decode_band.md segment C §5-§7
// (one window, nw = 8 v the shape's best split; the two-launch rows are the
// balanced grid of §5, chosen by the tail rule below, so their `split` stays
// 1).  A shape without a row gets the generic rule with the 192-row M.
static const bf_rule k_bf_tall_rules[] = {
    {34816, 5120, 8, 1},    // gate+up   136 bands -> two-launch, tail S = 8
    {17408, 5120, 8, 1},    // gate+up half: 68 bands, one round + 4 idle
    {5120, 17408, 8, 6},    // down      S = 6 (212.5 us, 50% of 1687)
    {5120, 6144, 8, 3},     // o_proj    S = 3 (102.6 us)
    {12288, 5120, 8, 4},    // q_proj    S = 4 (182.1 us); nw = 6 / S = 2 is
                            // the 128-CTA grid and is swept by the bench
    {10240, 5120, 8, 3},    // lin.in_qkv S = 3 (147.0 us)
    {6144, 5120, 8, 5},     // lin.in_z   S = 5 (109.0 us at 120 CTAs; S = 4 was
                            // 119.9, and both 6 (132.6) and nw = 4 (146.4) lose)
    {1024, 5120, 4, 8},     // k/v       8 bands of 128 columns, split 8 -> 64
                            // CTAs; nw = 2 / 16 bands halves the A reuse and
                            // costs 53.8 us against 42.5.  S >= 10 falls off a
                            // cliff (171 us) -- keep it at 8.
    {248320, 5120, 8, 1},   // lm_head   970 bands -> two-launch, tail S = 6
    {14336, 5120, 7, 2},    // GDN qkv_proj: nw = 7 / S = 2 is 1.1 / 0.4 / 1.1 /
                            // 2.1% faster at M = 144 / 160 / 176 / 192 (ABBA
                            // five-cell gate on the (az) body, bit-exact): the tile
                            // is 224 columns, so 14336 = 64 bands exactly and
                            // the split-2 grid is 128 CTAs = two full waves,
                            // against 56 bands and 112 CTAs at nw = 8.  nw = 8
                            // was the older choice (10.7% faster than nw = 4 on
                            // the pre-(az) body); the generic rule leaves this
                            // shape on nw = 4 with a deeper split.
};

static const bf_rule* bf_tall_rule_for(int N, int K) {
  for (unsigned i = 0; i < sizeof(k_bf_tall_rules) / sizeof(k_bf_tall_rules[0]); ++i)
    if (k_bf_tall_rules[i].N == N && k_bf_tall_rules[i].K == K)
      return &k_bf_tall_rules[i];
  return nullptr;
}

// Depth-2 B prefetch (gemm_kernel_128_bf16_p2, kernels/decode128_bf16.hip):
// four B slots with block k+2 issued at block k, so a load has two bodies to
// cover DRAM latency instead of one.  Measured a win only where the grid is
// thin enough that one body is not enough time -- the o_proj cell at nw = 8,
// split = 3: 62.7 us against 82.1 for the shipped body, while at split >= 4
// the shipped body is equal or better (78.0 vs 76.5 at split = 4).  Every
// other rule keeps the shipped body; the symbol is otherwise unused.
static int bf_p2_for(int N, int K) {
  return (N == 5120 && K == 6144) ? 1 : 0;
}

static int bf_tile_for(int M) {
  if (M <= 32) return 32;
  if (M <= 64) return 64;
  if (M <= BF16_MAX_TILE) return 128;
  return 0;
}

static int bf_tall_for(int M) { return M > BF16_TALL_MIN_M && M <= BF16_TALL_MAX_M; }

static int bf_prefill_for(int M) { return M > BF16_PREFILL_MIN_M; }

// Guard for the prefill route (M > 192, and the fallback for 129..192 shapes
// the 192-row tile refuses).  Returns 0 or E_SHAPE only -- there is no grid
// floor here: a 193-row call has one M tile and the caller chose this entry.
// See the file header for the constraints.
static int bf_prefill_guard(int M, int N, int K) {
  if (M > BF16_PREFILL_MAX_M) return HCU_BF16_E_SHAPE;
  if (K % 32) return HCU_BF16_E_SHAPE;     // shared packs are 32-k-block granular
  if (N % 8) return HCU_BF16_E_SHAPE;      // 16 B store = 8 bf16
  const unsigned long long pm = ((unsigned long long)M + 255ull) & ~255ull;
  const unsigned long long pn = ((unsigned long long)N + 255ull) & ~255ull;
  if (pm * (unsigned long long)K * 2ull >= BF16_MAX_PACKED_BYTES)
    return HCU_BF16_E_SHAPE;
  if (pn * (unsigned long long)K * 2ull >= BF16_MAX_PACKED_BYTES)
    return HCU_BF16_E_SHAPE;
  // C is addressed with the same 32-bit offsets: the 8192 x 248320 lm_head
  // cell is 4.068 GB and fits, anything wider would wrap.
  if ((unsigned long long)M * (unsigned long long)N * 2ull >= BF16_MAX_PACKED_BYTES)
    return HCU_BF16_E_SHAPE;
  // Shared workspace: the prefill route writes wsA only (split pinned to 1).
  if (pm * (unsigned long long)K * 2ull >= BF16_PREFILL_WS_BYTES)
    return HCU_BF16_E_SHAPE;
  return 0;
}

// Split-K: fill to BF16_TARGET_CTAS, then retreat while the planes cost more
// traffic than the payload they help, or while a slice gets too short.  Both
// bounds are the ones the fp8 plan measured (src/dispatch.cpp, docs/DESIGN.md
// §8.3); the ledger's table already sits at their optimum for every shape in
// it, so this only ever fires for a shape the table does not know.
static int bf_split_for(int M, int N, int K, int tiles) {
  int s = (BF16_TARGET_CTAS + tiles - 1) / tiles;
  if (s > BF16_MAX_SPLIT) s = BF16_MAX_SPLIT;
  while (s > 1 &&
         (long long)2 * s * M * N * 4 > (long long)N * K * 2)
    --s;
  const int pairs = K >> 6;
  while (s > 1 && pairs / s < BF16_MIN_PAIRS_PER_SPLIT) --s;
  return s;
}

// Overrides for sweeps: pin the split count or the wave count.  0 = use the
// plan.  Same purpose as the fp8 entry point's overrides -- the rule table is a
// set of measured optima, so a sweep has to be able to hold nw fixed and move
// the split, which the plan cannot express.
static int g_bf16_split_override = 0;
static int g_bf16_nw_override = 0;
// Dynamic LDS request for the half-height prefill route; 0 = the plan's 16 KB.
static int g_bf16_lds_override = 0;
// 0 = the rule decides, 1 = force the depth-2 body, 2 = force the shipped one.
static int g_bf16_p2_override = 0;
static int g_bf16_ks2_override = 0;
// 0 = the 128-row tile, 1 = the row split (two 64-row tiles over one band).
static int g_bf16_rs64_override = 0;
// 0 = plain B loads, 1 = the evict-first (slc) instantiations.
static int g_bf16_slc_override = 0;
// 0 = the rule decides; otherwise the two-launch tail's split-K factor.
static int g_bf16_tail_split_override = 0;
// 0 = the rule decides; 1 = force the half-height prefill grid (128 rows),
// 2 = force the full-height one (256 rows).  A sweep axis for the prefill
// route, whose height rule only looks at the CTA count.
static int g_bf16_tm128_override = 0;

// Plan for the 192-row tile (M = 129..192).  Same shape as the decode plans but
// its own measured table: at this height the matrix pipe, not HBM, sets the
// pace, so the M = 128 optima do not carry over (docs/measurements/
// bf16_decode_band.md segment C §6-§7).  Every failure is a fall-through, not a refusal:
// the caller then runs the 256-row prefill route, which accepts K % 32 and any
// N % 8, so a 129..192 call always has a correct route.
static int bf_tall_plan_make(int M, int N, int K, bf_plan* p) {
  if (K % 64) return HCU_BF16_E_SHAPE;   // the body's split granularity is a
                                         // 64-element k-block pair
  if (N % 32) return HCU_BF16_E_SHAPE;
  if ((long long)M * (long long)N >= 2147483647LL) return HCU_BF16_E_SHAPE;
  const unsigned long long pn = ((unsigned long long)N + 255ull) & ~255ull;
  if (pn * (unsigned long long)K * 2ull >= BF16_MAX_PACKED_BYTES)
    return HCU_BF16_E_SHAPE;
  const bf_rule* r = bf_tall_rule_for(N, K);
  int nw = r ? r->nw : 8;
  if (nw > BF16_192_NW) nw = BF16_192_NW;      // 64*nw threads, launch_bounds in the kernel
  while (nw > 1 && (N % (32 * nw)) != 0) nw >>= 1;
  // Sweep axis: pin the wave count (BF16_TALL_NW).  Any nw the shape divides
  // is legal: the packed-B addressing is per 32-column band
  // (B + (band >> 3) * 8192 + (band & 7) * 1024), the C epilogue is
  // wave-private, and the A copy is handed out round-robin, so a CTA whose nw
  // does not divide 8 simply straddles two packed 256-column groups.  The tile
  // is therefore 32 * nw columns wide, not always 256: nw = 7 over N = 14336
  // is exactly 64 bands of 224 columns (the shipped nw = 8 is 56 tiles of
  // 256, which cannot fill 64 CUs evenly at split 2 -- 112 CTAs).  The
  // compile-time pin is the default; the runtime override below it wins, so
  // one process can A/B both widths against the same binary.
  if (BF16_TALL_NW > 0 && BF16_TALL_NW <= BF16_192_NW &&
      (N % (32 * BF16_TALL_NW)) == 0)
    nw = BF16_TALL_NW;
  if (g_bf16_nw_override > 0 && g_bf16_nw_override <= BF16_192_NW &&
      (N % (32 * g_bf16_nw_override)) == 0)
    nw = g_bf16_nw_override;
  if ((N % (32 * nw)) != 0) return HCU_BF16_E_SHAPE;
  const int tiles = N / (32 * nw);
  int split = r ? r->split : bf_split_for(BF16_TALL_TILE, N, K, tiles);
  if (g_bf16_split_override > 0) split = g_bf16_split_override;
  const int pairs = K >> 6;
  if (split > 1 && pairs / split < BF16_MIN_PAIRS_PER_SPLIT) split = 1;
  int lds = BF16_TALL_TILE * 128;               // 2 A stages of 12 KB
  // A-ring depth (section (af)).  The body's stage count is a compile-time
  // choice in kernels/decode192_bf16.hip; the request has to follow it or the
  // launch silently under-requests, so both read the same macro.  Depth 2 is
  // the shipped value and leaves this byte-identical.
  const int pm_ = (M + 15) & ~15;               // the padded height the body copies
  const int a_stage_ = BF16_192_TIGHT_A ? pm_ * 64 : 12288;
  if (BF16_192_STAGES * a_stage_ > lds) lds = BF16_192_STAGES * a_stage_;
  // Sweep axis (section (af)): pin the request without a rebuild.  The body
  // needs max(BF16_192_STAGES * a_stage_, nw * 2048) bytes, so a smaller
  // request is refused here -- it would corrupt, not squeeze -- and a larger
  // one only reserves LDS.
  if (g_bf16_lds_override >= BF16_192_STAGES * a_stage_ &&
      g_bf16_lds_override >= 24576)
    lds = g_bf16_lds_override;
  if (nw * 2048 > lds) lds = nw * 2048;
  p->tm = BF16_TALL_TILE;
  p->nw = nw;
  p->lds = lds;
  p->tiles = tiles;
  p->split = split;
  // The padded height is M rounded up to a 16-row fragment, not the tile's 192
  // rows: the live-row instantiation (kernels/decode192_bf16.hip, the NM
  // template argument) copies and multiplies only those fragments, so a caller
  // at M = 140 costs 144 rows instead of 192.  Same arithmetic per live row;
  // the pack, and therefore the caller's wsA, follow the padded height.
  p->pad_m = pm_;
  p->pad_n = (N + 255) & ~255;
  p->p2 = 0;
  p->tm128 = 0;
  p->ks2 = 0;
  return 0;
}

// The tall tile's launch symbol for a padded height.  M = 192 exactly is the
// base symbol (the 12-fragment form, no store predicate); every other height
// is the EDGE form of its own fragment count.  A shape whose padded height
// equals M still takes EDGE, because an odd fragment count rounds the
// accumulator up to a whole pair of m-frags and the last one must not store.
static int tall_launch(const bf_plan& p, void* A, void* B, void* C, float* sa,
                       float* sb, int M, int N, int K, hipStream_t stream) {
  const dim3 grid((unsigned)p.tiles, (unsigned)p.split);
  const dim3 blk((unsigned)(64 * p.nw));
  const size_t lds = (size_t)p.lds;
  if (M == BF16_TALL_TILE) {
    const int rc = set_max_dyn_lds((const void*)gemm_kernel_192_bf16);
    if (rc) return rc;
    hipLaunchKernelGGL(gemm_kernel_192_bf16, grid, blk, lds, stream, A, B, C,
                       sa, sb, M, N, K);
    return 0;
  }
#define HCU_TALL_LAUNCH(SYM)                                                   \
  do {                                                                         \
    const int rc_ = set_max_dyn_lds((const void*)SYM);                         \
    if (rc_) return rc_;                                                       \
    hipLaunchKernelGGL(SYM, grid, blk, lds, stream, A, B, C, sa, sb, M, N, K,  \
                       p.pad_m);                                               \
    return 0;                                                                  \
  } while (0)
  switch (p.pad_m) {
    case 144: HCU_TALL_LAUNCH(gemm_kernel_192_bf16_edge144);
    case 160: HCU_TALL_LAUNCH(gemm_kernel_192_bf16_edge160);
    case 176: HCU_TALL_LAUNCH(gemm_kernel_192_bf16_edge176);
    default:  HCU_TALL_LAUNCH(gemm_kernel_192_bf16_edge);
  }
#undef HCU_TALL_LAUNCH
}

static int bf_plan_make(int M, int N, int K, bf_plan* p) {
  p->rs64 = 0;
  p->slc = 0;
  if (M > BF16_TALL_MIN_M) {
    if (bf_tall_for(M)) {
      const int rc = bf_tall_plan_make(M, N, K, p);
      if (rc == 0) return 0;
    }
    const int rc = bf_prefill_guard(M, N, K);
    if (rc) return rc;
    p->nw = BF16_PREFILL_NW;
    p->tiles = (N + 255) >> 8;       // x grid: one 256-column group per CTA
    p->split = 1;                    // no split-K: the prefill kernel has no
                                     // fp32 plane path
    p->pad_m = (M + 255) & ~255;     // packed A rows (whole 256-row tiles)
    p->pad_n = (N + 255) & ~255;     // packed B columns (whole 256-col groups)
    p->p2 = 0;
    // Tile height for this grid size (see BF16_PREFILL128_MAX_CTAS).  `tm`
    // stays the 256-row prefill route's value -- it is what the B packer and
    // the tail rule key on -- and `tm128` selects the half-height launch.
    p->tm = BF16_PREFILL_TILE;
    // Sweep axis: the height rule below keys on the CTA count, and a shape
    // with a very large M sits far above its cut whatever the tile height
    // does.  1 forces the half-height grid, 2 the full-height one; the split
    // rule then runs as usual (a thin forced grid still gets its split).
    // Measured exception, M = 193..512 (docs/w12/records/2026-11-m160.md (v)):
    // the two K = 5120 attention-side shapes want the full-height tile across
    // the whole band even though the rule above would pick the half-height
    // grid (56/64 tiles x 1-2 row tiles = 56..128 CTAs, inside the 160-CTA
    // cut).  pad_m/tile = 2 there, so the half-height route streams their
    // 147/168 MB B twice; they are bandwidth-bound in this band and the
    // full-height grid's single B pass pays back the CTAs it gives up
    // (measured 1.23-1.32x on both shapes at M = 256/384/512, ABBA, one arm
    // per process).  It is shape-keyed rather than a grid-count rule because
    // the same counts go the other way on q_proj/lin_in_*/gate_up/down; see
    // the per-shape table in the record.
    //
    // Section (x) narrows the scope to pad_m == 512 (M = 257..512), i.e. the
    // cells where the full-height grid has two M-tiles over each B band.  At
    // pad_m == 256 the height was never the defect: the split rule below was,
    // and with S = 1 the half-height pair of 128-row CTAs over one 256-column
    // group is 1.09x faster than the full-height tile (and bit-exact with it).
    const int kBand = K == 5120 && (N == 14336 || N == 16384);
    const int kFullBand = kBand && p->pad_m == 512;
    const int half = g_bf16_tm128_override == 1 ? 1
                     : g_bf16_tm128_override == 2 ? 0
                     : kFullBand ? 0
                     : (p->tiles * (p->pad_m / BF16_PREFILL_TILE) <=
                        BF16_PREFILL128_MAX_CTAS);
    if (half) {
      p->tm128 = 1;
      p->lds = BF16_PREFILL128_LDS;
      // Sweep axis (section (ae)): pin the dynamic LDS request so "does the
      // request set residency" can be measured.  The 128-row body needs
      // exactly max(2 A stages x 8 KB, nw x 2 KB epilogue slab) = 16 KB
      // (the slab overlays the dead A ring), so a smaller request is refused
      // here -- it would corrupt, not just squeeze -- and a larger one only
      // reserves LDS.  0 leaves the plan byte-identical.
      if (g_bf16_lds_override >= BF16_PREFILL128_LDS) p->lds = g_bf16_lds_override;
    } else {
      p->tm128 = 0;
      p->lds = BF16_PREFILL_LDS;
    }
    // Split-K over that grid (see BF16_PREFILL_MAX_SPLIT).  Only the
    // half-height route has a plane path, and its CTA count is the one the
    // shortfall is measured against, so nothing else ever splits here.
    if (p->tm128) {
      const int ctas = p->tiles * (p->pad_m / BF16_PREFILL128_TILE);
      const int nkb = K >> 5;
      int s = 1;
      while (s < BF16_PREFILL_MAX_SPLIT &&
             ctas * s < BF16_PREFILL_SPLIT_TARGET_CTAS)
        s <<= 1;
      // Second rung: a further doubling while the grid is still under 2.5
      // rounds and the doubled slice is still long enough to amortise its
      // plane.  At M = 512 this takes `down` from 2 to 4 (-9.5%) and leaves
      // `o_proj`/`q_proj`/`in_qkv` at their first rung; at M = 1024 it takes
      // `down` from 1 to 2 (-13.1%) and leaves `o_proj` at 1.
      while (s < BF16_PREFILL_MAX_SPLIT &&
             ctas * s < BF16_PREFILL_SPLIT_TARGET_CTAS2 &&
             nkb / (s << 1) >= BF16_PREFILL_LONG_SLICE_KBLOCKS &&
             (unsigned long long)(s << 1) * (unsigned long long)M *
                     (unsigned long long)N * 4ull <=
                 BF16_PREFILL_PLANES_BYTES)
        s <<= 1;
      while (s > 1 && ((nkb % s) || nkb / s < BF16_PREFILL_MIN_KBLOCKS))
        s >>= 1;
      while (s > 1 && (unsigned long long)s * (unsigned long long)M *
                          (unsigned long long)N * 4ull >
                          BF16_PREFILL_PLANES_BYTES)
        s >>= 1;
      p->split = s;
      // Section (ad): the one cell whose grid the rungs above cannot fill.
      // `down` at pad_m = 256 launches 40 CTAs and the first rung stops at
      // S = 4 because 40 * 4 = 160 is its own target, while its deep K (544
      // k-blocks) still leaves 68-block slices at S = 8 -- over
      // BF16_PREFILL_MIN_KBLOCKS and at exactly 320 CTAs, the second rung's
      // target.  The second rung's 128-block long-slice test never lets it
      // through, and that test was measured for a 40-block slice (q_proj at
      // M = 256), not for one 1.7 rounds longer.  Measured (ABBA, one process
      // per arm, min of four graph windows, dmax inside the fp32 gate):
      // 4.30% faster at M = 224 (279.96 -> 267.92 us) and 3.66% at M = 256
      // (283.80 -> 273.42 us), 320 CTAs = 5.0/CU.
      //
      // Shape- and band-keyed like the kBand rule below, and with the same
      // guards the rungs use, so no other cell can inherit it: at
      // pad_m = 512 this shape already has 320 CTAs at S = 4, its 60/80 MiB
      // S = 8 planes are over the 48 MiB bound anyway, and the band key keeps
      // the rule out of every other shape.  The plan diff it produced is
      // exactly the four pad_m = 256 cells, M = 193/224/255/256 (129..192 sit
      // on the 192-row route, which never enters this branch).
      if (N == 5120 && K == 17408 && p->pad_m == BF16_PREFILL_TILE) {
        const int s8 = 8;
        if (s8 > p->split && (nkb % s8) == 0 &&
            nkb / s8 >= BF16_PREFILL_MIN_KBLOCKS &&
            ctas * s8 >= BF16_PREFILL_SPLIT_TARGET_CTAS2 &&
            (unsigned long long)s8 * (unsigned long long)M *
                    (unsigned long long)N * 4ull <=
                BF16_PREFILL_PLANES_BYTES)
          p->split = s8;
      }
      // Measured (section (x)): at pad_m = 256 the first rung above doubles the
      // grid to 112/128 CTAs and pays a 14.7/16.8 MB fp32 plane write plus a
      // ksum pass (21/24 MB read) for it, and loses 34%/38% on these two
      // shapes.  The 128-row pair over one 256-column group already halves each
      // CTA's packed-B stream; splitting K adds plane traffic without adding
      // any B sharing, so S = 1 is the optimum here.  Shape- and band-keyed,
      // like kBand above -- `down` at this M wants its split.
      if (kBand && p->pad_m == BF16_PREFILL_TILE) p->split = 1;
      // Sweep hook (docs/w12/records/2026-11-m160.md (x)): pin S here so the
      // half-height grid can be measured without its planes -- the pair of
      // 128-row CTAs over one 256-column group is the only structure that puts
      // two CTAs on one packed-B band, so S = 1 is the clean comparison
      // against the full-height route.  Only the half-height route has the
      // plane path these slices use; 0 leaves the rule untouched.
      if (g_bf16_split_override > 0 && g_bf16_split_override <= BF16_PREFILL_MAX_SPLIT &&
          (nkb % g_bf16_split_override) == 0 &&
          nkb / g_bf16_split_override >= BF16_PREFILL_MIN_KBLOCKS &&
          (unsigned long long)g_bf16_split_override * (unsigned long long)M *
                  (unsigned long long)N * 4ull <=
              BF16_PREFILL_PLANES_BYTES)
        p->split = g_bf16_split_override;
    }
    // Sweep axis, full-height route only (docs/w12/records/2026-11-m160.md
    // (x)): shrink the CTA from 256 to 128 columns so the same 256-row tile is
    // handed out to twice as many CTAs at the same total B traffic -- the
    // 32-column bands are a partition, so only the 2.6 MB packed A is read
    // twice.  This is the experiment that tells "the band is short of CTAs and
    // CTAs/CU" apart from "each 256-column CTA is latency-bound", and it is a
    // sweep hook only: 0 leaves the plan byte-identical, and the 8192^3 cell
    // keeps its shape-locked 512-thread kernel.
    if (g_bf16_nw_override == 4 && (N % 128) == 0 && p->split <= 1 &&
        !(M == 8192 && N == 8192 && K == 8192)) {
      p->nw = 4;
      p->tiles = N / 128;
    }
    // Sweep axis, section (z): 224-column CTA (7 waves).  Legal only where the
    // 32-column bands divide into whole CTAs, i.e. N % 224 == 0 -- N = 14336 is
    // 448 bands = 64 CTAs.  Both heights take it: the half route at pad_m = 256
    // goes 56 x 2 = 112 -> 64 x 2 = 128 CTAs, the full route at pad_m = 512
    // goes 56 x 2 = 112 -> 64 x 2 = 128, so both land exactly on 2 CTAs/CU.
    if (g_bf16_nw_override == 7 && (N % 224) == 0 && p->split <= 1 &&
        !(M == 8192 && N == 8192 && K == 8192)) {
      p->nw = 7;
      p->tiles = N / 224;
    }
    return 0;
  }
  const int tm = bf_tile_for(M);
  if (tm == 0) return HCU_BF16_E_SHAPE;
  const bf_rule* r = bf_rule_for(N, K);
  int nw = r ? r->nw : 4;
  const int cap = tm >> 4;                 // waves a tile can feed: 2 / 4 / 8
  if (nw > cap) nw = cap;
  while (nw > 1 && (N % (32 * nw)) != 0) nw >>= 1;
  // The GDN pair wants the wider wave group on the 128-row tile.  Neither
  // shape has a row in the tables above, so both take the default nw = 4;
  // measured on build/bf16_ship.so c65eaec1 (ABBA, fresh processes, one arm
  // per process, card 0/5) nw = 8 at the same split is 4.3% faster at M = 128
  // (144.54 -> 138.42 us for 16384, 140.53 -> 135.42 for 14336) and 3.9/3.8%
  // at M = 96, which together are every M the 128-row tile serves.  Deeper
  // splits are not the answer here: S = 3/4/6/8 are 10-60% worse on both.
  if (tm == 128 && (N % (32 * 8)) == 0 &&
      ((N == 16384 && K == 5120) || (N == 14336 && K == 5120)))
    nw = 8;
  if (g_bf16_nw_override > 0 && g_bf16_nw_override <= cap &&
      (N % (32 * g_bf16_nw_override)) == 0)
    nw = g_bf16_nw_override;
  if ((N % (32 * nw)) != 0) return HCU_BF16_E_SHAPE;
  const int tiles = N / (32 * nw);
  int split = r ? r->split : bf_split_for(M, N, K, tiles);
  // Two shapes carry their own split per tile height.  The rule table above is
  // the M = 128 optimum, and it does not carry down: `o_proj` at M = 128 wants
  // S = 3 because its depth-2 body reads 62.7 us there against 78.0 at S = 4,
  // while the same shape on the 32-row tile is 8-13% faster at S = 5 and on the
  // 64-row tile 4-5% faster at S = 6 (docs/perf.md 6.4-6.5).  `down` moves the
  // other way and only by about a percent: S = 6 is the M = 128 optimum, the
  // 32-row tile prefers 5 and the 64-row tile 8.  A sweep override still wins.
  if (N == 5120 && K == 6144) {                // o_proj
    if (tm == 32) split = 5;
    else if (tm == 64) split = 6;
  } else if (N == 5120 && K == 17408) {        // down
    if (tm == 32) split = 5;
    else if (tm == 64) split = 8;
  } else if (N == 16384 && K == 5120) {        // GDN in_proj_qkvz (bf16 SGLang)
    // The table has no row for this shape, so the generic rule stops at
    // `tiles` CTAs (128 at tm = 64) and leaves the machine latency-bound:
    // 100.5 us at S = 2 against 136.5 unsplit at M = 36 (0.99 v 0.73 of the
    // 1687 GB/s payload denominator), and 105.8 v 135.9 at M = 64.  The
    // 128-row tile moves the same way, 138.5 v 160.3 at M = 128.  Wider
    // splits lose again (S = 3 / 4 / 6 are 114.9 / 118.2 / 122.7), so this
    // is the one cell.  nw is unaffected: 4 and 8 tie at S = 2.
    //
    // The 32-row tile (M <= 32) wants the same split, and by more: 91.3 us
    // against 113.3 at M = 1 and 92.9 against 113.8 at M = 9, i.e. 1837 GB/s
    // of payload -- the unsplit grid is 256 CTAs of one 64-column band each,
    // which is not enough resident work to keep HBM busy.  So the split is
    // the shape's plan on every decode tile, not only the tall ones.
    split = 2;
  } else if (N == 14336 && K == 5120) {        // GDN qkv_proj (bf16 SGLang)
    // Same story one band lower, and this shape has no row in the table
    // either: 81.4 us at S = 2 against 111.5 unsplit at M = 1 (1440 -> 1803
    // GB/s of payload), 82.5 against 111.5 at M = 9.
    split = 2;
  }
  if (g_bf16_split_override > 0) split = g_bf16_split_override;
  const int pairs = K >> 6;
  if (split > 1 && pairs / split < BF16_MIN_PAIRS_PER_SPLIT) split = 1;
  int lds = tm * 128;                      // 2 A stages of (tm/2)*128 bytes
  if (nw * 2048 > lds) lds = nw * 2048;    // the epilogue's wave-private slab
  int tiles_v = tiles;
  // Intra-CTA 2-way K split (gemm_128_bf16_ks2): 128-column bands -- four per
  // CTA -- with the K split inside the CTA, so there is no plane and no ksum.
  // Only the 128-row tile has it, and nothing routes to it yet: the shape rule
  // is a separate change.  hcu_bf16_gemm_ks2_override(1) turns it on for a
  // measurement; the guard it needs is an even k-block-pair count (K % 128)
  // and N a multiple of 128, plus the 64-CTA grid floor.
  int ks2 = 0;
  if (tm == 128 && g_bf16_ks2_override == 1 && (pairs & 1) == 0 &&
      (N & 127) == 0 && (N >> 7) >= 64) {
    ks2 = 1;
    nw = 8;
    tiles_v = N >> 7;
    split = 1;
    lds = 32768;                           // 4 A stages; the reduce overlays
  }
  // Row split (kernels/decode64_bf16.hip with gridDim.z = 2): a 65..128-row
  // call as two 64-row tiles over the same bands, full K, no planes and no
  // ksum.  The 64-row body takes at most 4 warps (its A stage is four 1 KB
  // wave slabs), so nw = 4 and the grid is 2 x N/128 CTAs -- twice the CTAs of
  // the 8-warp 128-row tile, at 4 CTAs/CU.  The two halves of a band read the
  // same packed B, which is what the L2 has to absorb: the whole wager.
  int rs64 = 0;
  if (tm == 128 && M > 64 && g_bf16_rs64_override == 1 && (N % 128) == 0 &&
      (N >> 7) >= 64) {
    rs64 = 1;
    nw = 4;
    tiles_v = N >> 7;
    split = 1;
    lds = 8192;                            // 2 A stages of 4 KB
    if (nw * 2048 > lds) lds = nw * 2048;
  }
  p->tm = rs64 ? 64 : tm;
  p->nw = nw;
  p->lds = lds;
  p->tiles = tiles_v;
  p->split = split;
  p->pad_m = rs64 ? ((M + 63) & ~63) : tm;
  p->pad_n = (N + 255) & ~255;
  p->p2 = bf_p2_for(N, K);
  if (g_bf16_p2_override == 1) p->p2 = 1;
  else if (g_bf16_p2_override == 2) p->p2 = 0;
  if (ks2) p->p2 = 0;
  if (rs64) p->p2 = 0;
  p->tm128 = 0;
  p->ks2 = ks2;
  p->rs64 = rs64;
  p->slc = g_bf16_slc_override == 1 ? 1 : 0;
  return 0;
}
// The two-launch composition of a plan: `main_tiles` of its `tiles` groups run
// as whole 64-CTA rounds, and the last `r = tiles % 64` run as one round of
// split-K CTAs into fp32 planes, then ksum into the last `n` columns of C.
// Nothing is packed twice -- the tail reads the same packed B.
struct bf_tail {
  int main_tiles, n, split;
};

// Only a decode-class tile (128 or 192 rows) with an unsplit main and a main of
// at least one full round qualifies; the split is 64/r, capped by the split-K
// ceiling and by the shortest slice the pipeline can hide.  The 192-row tile
// uses the same rule and its own tail symbol (the same packed-B addressing).
static int bf_tail_make(const bf_plan& p, int N, int K, bf_tail* t) {
  if ((p.tm != 128 && p.tm != BF16_TALL_TILE) || p.split != 1) return -1;
  const int r = p.tiles % 64;
  if (r == 0 || p.tiles - r < 64) return -1;
  int s = 64 / r;
  if (g_bf16_tail_split_override > 0) s = g_bf16_tail_split_override;
  if (s > BF16_MAX_SPLIT) s = BF16_MAX_SPLIT;
  const int pairs = K >> 6;
  while (s > 1 && pairs / s < BF16_MIN_PAIRS_PER_SPLIT) --s;
  if (s < 2) return -1;
  t->main_tiles = p.tiles - r;
  t->n = r * 32 * p.nw;              // the tail's columns
  t->split = s;
  return (t->n > 0 && t->n < N) ? 0 : -1;
}

// Sizes the tail's fp32 planes: split*M*n floats.  Returns 0 when the shape has
// a two-launch composition, -1 otherwise.
extern "C" int hcu_bf16_gemm_tail_plan(int M, int N, int K, int* main_tiles,
                                       int* tail_n, int* tail_split) {
  bf_plan p;
  if (M <= 0 || N <= 0 || K <= 0) return -1;
  if (bf_plan_make(M, N, K, &p)) return -1;
  bf_tail t;
  if (bf_tail_make(p, N, K, &t)) return -1;
  if (main_tiles) *main_tiles = t.main_tiles;
  if (tail_n) *tail_n = t.n;
  if (tail_split) *tail_split = t.split;
  return 0;
}

extern "C" int hcu_bf16_gemm_guard(int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) return HCU_BF16_E_SHAPE;
  if (M > BF16_TALL_MIN_M) {
    // 129..192 has the 192-row tile; every other M above 128 (and a 129..192
    // shape the tall tile refuses) runs the prefill route.  The guard is the
    // plan's own decision, so the plan query and the launch cannot disagree.
    bf_plan tall;
    if (bf_tall_for(M) && bf_tall_plan_make(M, N, K, &tall) == 0) return 0;
    return bf_prefill_guard(M, N, K);
  }
  if (bf_tile_for(M) == 0) return HCU_BF16_E_SHAPE;
  if (K % 64) return HCU_BF16_E_SHAPE;     // the pipeline turn is two 32-wide
                                           // k-blocks
  if (N % 32) return HCU_BF16_E_SHAPE;
  if ((long long)M * (long long)N >= 2147483647LL) return HCU_BF16_E_SHAPE;
  bf_plan p;
  if (bf_plan_make(M, N, K, &p)) return HCU_BF16_E_SHAPE;
  // The floor is a fallback heuristic for shapes without a measured row: a
  // grid below one resident round is usually worse than the caller's fallback.
  // A row in the table is itself the measured optimum, and one of them (o_proj
  // at 60 CTAs with the depth-2 body) is deliberately below the floor, so the
  // floor only applies where the generic rule picked the plan.
  if (!bf_rule_for(N, K) && p.tiles * p.split < 64) return HCU_BF16_E_GRID;
  return 0;
}

extern "C" int hcu_bf16_gemm_plan(int M, int N, int K, int* tm, int* nw,
                                  int* lds, int* tiles, int* split, int* pad_m,
                                  int* pad_n) {
  bf_plan p;
  const int rc = bf_plan_make(M, N, K, &p);
  if (rc) return rc;
  if (tm) *tm = p.tm;
  if (nw) *nw = p.nw;
  if (lds) *lds = p.lds;
  if (tiles) *tiles = p.tiles;
  if (split) *split = p.split;
  if (pad_m) *pad_m = p.pad_m;
  if (pad_n) *pad_n = p.pad_n;
  return 0;
}

// Dynamic LDS above the 64 KB default needs the ceiling raised on the symbol
// before its first launch; idempotent, and it is the only signal that the
// request was refused, so it is checked rather than left to fail on the stream.
static int set_max_dyn_lds(const void* fn) {
  return hipFuncSetAttribute(fn, hipFuncAttributeMaxDynamicSharedMemorySize,
                             65536) == hipSuccess
             ? 0
             : HCU_BF16_E_LAUNCH;
}

static int pack_a_bf16(void* A, void* dst, float* sa, float* sb, int M, int N,
                       int K, int pad_m, hipStream_t stream) {
  // 16 B per thread, 512 threads; round up, the kernel returns early once the
  // k-block index is past K/32.
  //
  // Platform erratum: a 512-thread launch whose grid falls in 281..299 blocks
  // runs 5-15x slow on this part.  A plain 16 B-per-thread store kernel
  // reproduces it on every card with the same argument values otherwise
  // unchanged (54 us at 281..288, 36 us at 289, back to 7 us at 300; grid 280
  // and 320 both fine), so it is an absolute block-count window and not a
  // modulo of the CU count.  It is invisible while the source is L2-resident
  // and costs 5-50 us per call once it is not, which is why it went unnoticed
  // in the decode ladder (grids 160/192/240).  The pack is the only launch here
  // whose grid varies finely with the shape: the 192-row tile at K = 6144 lands
  // on 288 exactly.  Hopping the grid costs a few empty blocks whose threads
  // compute a k-block index >= K/32 and return -- the tile is still covered by
  // exactly one chunk per thread, so the packed bytes do not change.
  long long n = ((long long)pad_m * K + 4095) / 4096;
  if (n >= 281 && n <= 299) n = 320;
  if (pad_m != M) {
    hipLaunchKernelGGL(pack_pad_kernel_bf16, dim3((unsigned)n), dim3(512), 0,
                       stream, A, dst, (void*)nullptr, sa, sb, M, N, K, pad_m);
  } else {
    hipLaunchKernelGGL(pack_kernel_bf16, dim3((unsigned)n), dim3(512), 0,
                       stream, A, dst, (void*)nullptr, sa, sb, M, N, K);
  }
  return 0;
}

static int pack_b_bf16(void* B, void* dst, float* sa, float* sb, int M, int N,
                       int K, int pad_n, bool nt, bool prefill,
                       hipStream_t stream) {
  const long long n = ((long long)pad_n * K + 2047) / 2048;
  if (nt)
    hipLaunchKernelGGL(packb_nt_kernel_bf16, dim3((unsigned)n), dim3(256), 0,
                       stream, B, dst, (void*)nullptr, sa, sb, M, N, K);
  else if (prefill)
    // Byte-identical to packb_kernel_bf16 except that the last group's high
    // fragment is zeroed instead of read past the end of a (N, K) weight when
    // N % 256 != 0 (kernels/glue_bf16_prefill.hip).
    hipLaunchKernelGGL(packb_prefill_kernel_bf16, dim3((unsigned)n), dim3(256),
                       0, stream, B, dst, (void*)nullptr, sa, sb, M, N, K);
  else
    hipLaunchKernelGGL(packb_kernel_bf16, dim3((unsigned)n), dim3(256), 0,
                       stream, B, dst, (void*)nullptr, sa, sb, M, N, K);
  return 0;
}

static int gemm_launch(const bf_plan& p, void* A, void* B, void* C, float* sa,
                       float* sb, int M, int N, int K, hipStream_t stream) {
  const dim3 grid((unsigned)p.tiles, (unsigned)p.split);
  // Prefill's y grid is the M-tile count and its z grid the split-K slice
  // count (z = 1 unless the half-height route splits); the plan reports pad_m,
  // from which the M-tile count follows.
  const dim3 pgrid((unsigned)p.tiles,
                   (unsigned)(p.pad_m / BF16_PREFILL_TILE));
  const dim3 pgrid128((unsigned)p.tiles,
                      (unsigned)(p.pad_m / BF16_PREFILL128_TILE));
  const dim3 pgrid128s((unsigned)p.tiles,
                       (unsigned)(p.pad_m / BF16_PREFILL128_TILE),
                       (unsigned)p.split);
  const dim3 blk((unsigned)(64 * p.nw));
  const bool edge = M < p.pad_m;
  int rc = 0;
  switch (p.tm) {
    case BF16_PREFILL_TILE:
      // Two heights over one route.  `tm128` is the half-height grid
      // (grid <= BF16_PREFILL128_MAX_CTAS CTAs): the same predicated store and
      // the same true M/N, only twice the bands.
      if (p.tm128) {
        // Split-K slice grid: C holds the fp32 plane buffer here (the entry
        // passes wsP in C's slot and the scale slots as null), and the reduce
        // is the decode route's ksum_bf16_kernel.
        if (p.split > 1) {
          rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill128_split);
          if (rc) return rc;
          hipLaunchKernelGGL(gemm_kernel_bf16_prefill128_split, pgrid128s, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K,
                             p.split);
          break;
        }
        if (p.nw == 7) {
          rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill128_nw7);
          if (rc) return rc;
          hipLaunchKernelGGL(gemm_kernel_bf16_prefill128_nw7, pgrid128, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
          break;
        }
        if (p.nw == 4) {
          rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill128_nw4);
          if (rc) return rc;
          hipLaunchKernelGGL(gemm_kernel_bf16_prefill128_nw4, pgrid128, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
          break;
        }
        rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill128);
        if (rc) return rc;
        hipLaunchKernelGGL(gemm_kernel_bf16_prefill128, pgrid128, blk,
                           (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      // Runtime-shaped prefill: stores predicate on the true M/N inside the
      // kernel, so there is no edge symbol and no trailing pad_m argument.
      // The exact 8192^3 cell keeps the shape-locked kernel (same 8-argument
      // ABI, ~0.2% faster in the same window).
      if (M == 8192 && N == 8192 && K == 8192) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_8192_bf16);
        if (rc) return rc;
        hipLaunchKernelGGL(gemm_kernel_8192_bf16, pgrid, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      if (p.nw == 4) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill_nw4);
        if (rc) return rc;
        hipLaunchKernelGGL(gemm_kernel_bf16_prefill_nw4, pgrid, blk,
                           (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      if (p.nw == 7) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill_nw7);
        if (rc) return rc;
        hipLaunchKernelGGL(gemm_kernel_bf16_prefill_nw7, pgrid, blk,
                           (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      rc = set_max_dyn_lds((const void*)gemm_kernel_bf16_prefill);
      if (rc) return rc;
      hipLaunchKernelGGL(gemm_kernel_bf16_prefill, pgrid, blk, (size_t)p.lds,
                         stream, A, B, C, sa, sb, M, N, K);
      break;
    case BF16_TALL_TILE:
      // The tall tile: one launch when the shape's split fills the grid,
      // otherwise the main launch of the two-launch composition (the tail
      // symbol reads bands [main_tiles*nw, tiles*nw) of the same packed B).
      // The symbol is the live-row form of the plan's padded height.
      rc = tall_launch(p, A, B, C, sa, sb, M, N, K, stream);
      if (rc) return rc;
      break;
    case 32:
      rc = set_max_dyn_lds((const void*)gemm_kernel_32_bf16);
      if (rc) return rc;
      if (edge)
        hipLaunchKernelGGL(gemm_kernel_32_bf16_edge, grid, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K);
      else
        hipLaunchKernelGGL(gemm_kernel_32_bf16, grid, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K);
      break;
    case 64: {
      rc = set_max_dyn_lds((const void*)gemm_kernel_64_bf16);
      if (rc) return rc;
      // The row split puts the 64-row tiles of one padded height on z, so a
      // 65..128-row call runs them side by side over the same bands.
      const dim3 g64((unsigned)p.tiles, (unsigned)p.split,
                     (unsigned)(p.rs64 ? (p.pad_m / 64) : 1));
      if (edge)
        hipLaunchKernelGGL(gemm_kernel_64_bf16_edge, g64, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K, p.pad_m);
      else
        hipLaunchKernelGGL(gemm_kernel_64_bf16, g64, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K);
      break;
    }
    default:
      if (p.ks2) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_128_bf16_ks2);
        if (rc) return rc;
        if (edge)
          hipLaunchKernelGGL(gemm_kernel_128_bf16_ks2_edge, grid, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K,
                             p.pad_m);
        else
          hipLaunchKernelGGL(gemm_kernel_128_bf16_ks2, grid, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      if (p.p2) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_128_bf16_p2);
        if (rc) return rc;
        if (edge)
          hipLaunchKernelGGL(gemm_kernel_128_bf16_p2_edge, grid, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K,
                             p.pad_m);
        else
          hipLaunchKernelGGL(gemm_kernel_128_bf16_p2, grid, blk, (size_t)p.lds,
                             stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      if (p.slc) {
        rc = set_max_dyn_lds((const void*)gemm_kernel_128_bf16_slc);
        if (rc) return rc;
        if (edge)
          hipLaunchKernelGGL(gemm_kernel_128_bf16_slc_edge, grid, blk,
                             (size_t)p.lds, stream, A, B, C, sa, sb, M, N, K,
                             p.pad_m);
        else
          hipLaunchKernelGGL(gemm_kernel_128_bf16_slc, grid, blk, (size_t)p.lds,
                             stream, A, B, C, sa, sb, M, N, K);
        break;
      }
      rc = set_max_dyn_lds((const void*)gemm_kernel_128_bf16);
      if (rc) return rc;
      if (edge)
        hipLaunchKernelGGL(gemm_kernel_128_bf16_edge, grid, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K, p.pad_m);
      else
        hipLaunchKernelGGL(gemm_kernel_128_bf16, grid, blk, (size_t)p.lds,
                           stream, A, B, C, sa, sb, M, N, K);
      break;
  }
  return 0;
}

// Tail launch of the two-launch grid: the last `t.n` columns, split-K'd into
// fp32 planes, reading the same packed B as the main launch (BAND0 = the main
// launch's last band + 1, BNG = the full group count).
static int gemm_tail_launch(const bf_plan& p, const bf_tail& t, void* A,
                            void* B, void* P, int M, int K,
                            hipStream_t stream) {
  const int rc = set_max_dyn_lds((const void*)gemm_kernel_128_bf16_tail);
  if (rc) return rc;
  const dim3 grid((unsigned)(t.n / (32 * p.nw)), (unsigned)t.split);
  const dim3 blk((unsigned)(64 * p.nw));
  hipLaunchKernelGGL(gemm_kernel_128_bf16_tail, grid, blk, (size_t)p.lds,
                     stream, A, B, P, (float*)nullptr, (float*)nullptr, M,
                     t.n, K, p.pad_m, p.pad_n >> 8, t.main_tiles * p.nw);
  return 0;
}

// The same composition on the 192-row tile.  Its reducer takes the column
// window and the output row stride separately (ksum_kernel_192), because the
// tail planes are compact while C's rows are N wide; the scales are the
// entry's ones vectors, offset to the window, so this route keeps the same
// epilogue contract as every other bf16 launch.
static int gemm_tail_launch_192(const bf_plan& p, const bf_tail& t, void* A,
                                void* B, void* P, void* C, float* sa,
                                float* sb, int M, int N, int K,
                                hipStream_t stream) {
  // The tail keeps the main launch's column tile.  Halving it (nw 8 -> 4) was
  // measured on the (az) body at gate_up M = 160: 64 -> 128 CTAs and a verified
  // 2 CTAs/CU, but the tail kernel stays at 31.7 us and the call is 1.94 us
  // (+0.70%) slower -- a CTA's bandwidth is proportional to the columns it
  // owns, so the wave count per CU, not the CTA count, is the invariant
  // (record (bb)).  Do not re-add the split tile.
  const dim3 grid((unsigned)(t.n / (32 * p.nw)), (unsigned)t.split);
  const dim3 blk((unsigned)(64 * p.nw));
#define HCU_TALL_TAIL(SYM)                                                     \
  do {                                                                         \
    const int rc_ = set_max_dyn_lds((const void*)SYM);                         \
    if (rc_) return rc_;                                                       \
    hipLaunchKernelGGL(SYM, grid, blk, (size_t)p.lds, stream, A, B, P,         \
                       (float*)nullptr, (float*)nullptr, M, t.n, K, p.pad_m,   \
                       p.pad_n >> 8, t.main_tiles * p.nw);                     \
  } while (0)
  // The tail's own live-row form: it is this launch, not the main one, that
  // writes the planes, so it must carry the same fragment count.
  switch (p.pad_m) {
    case 144: HCU_TALL_TAIL(gemm_kernel_192_bf16_tail144); break;
    case 160: HCU_TALL_TAIL(gemm_kernel_192_bf16_tail160); break;
    case 176: HCU_TALL_TAIL(gemm_kernel_192_bf16_tail176); break;
    default:  HCU_TALL_TAIL(gemm_kernel_192_bf16_tail); break;
  }
#undef HCU_TALL_TAIL
  hipLaunchKernelGGL(
      ksum_kernel_192,
      dim3((unsigned)((t.n + 1023) / 1024), (unsigned)M), dim3(128), 0,
      stream, (float*)P, (void*)((char*)C + (size_t)(N - t.n) * 2u), sa,
      sb + (N - t.n), M, t.n, N, t.split);
  return 0;
}

// ---------------------------------------------------------------------------
// (bu) fused plane reduction.  On the 192-row tile at split 2 the whole grid is
// resident (2 CTAs/CU x 64 CUs), so the consumer slice can wait inside the
// kernel for its tile's producer plane, add it in the reducer's order and store
// C itself: the last slice writes no plane and no ksum launch follows.  The
// wait is only deadlock-free while every CTA is resident, so the gate below
// queries the occupancy of the exact symbol and refuses otherwise.  Default
// off; hcu_bf16_gemm_fuse_planes(1) enables it.
static int g_bf16_fuse_planes = 1;   // candidate build: default on
static int g_bf16_fuse_calls = 0;
extern "C" void hcu_bf16_gemm_fuse_planes(int v) { g_bf16_fuse_planes = v; }
extern "C" int hcu_bf16_gemm_fuse_calls(void) { return g_bf16_fuse_calls; }

// (dk) Fold the 2048-column tail's 64 (tile, slice) chunks into the main
// launch: the first `tiles*S` main CTAs run one chunk each after their own C
// store, and the tail launch disappears.  Same chunks, same K slices, same
// plane layout and ksum order, so exactness is by construction.  The tail
// instantiation is untouched (only its index source changes), so the planes are
// the shipped bytes.  Gated on the 192-row tile at pad_m = 160 and nw = 8, the
// only combination the symbol is built for; every other shape takes the
// two-launch path.
static int g_bf16_fold_tail = 1;   // landed: the fold is the default
static int g_bf16_fold_calls = 0;
extern "C" void hcu_bf16_gemm_fold_tail(int v) { g_bf16_fold_tail = v; }
extern "C" int hcu_bf16_gemm_fold_calls(void) { return g_bf16_fold_calls; }

// (dp) The eight-CTA rendezvous inside the fold launch: the reducer runs on the
// same tile's own producers, so no grid-wide wait is needed and the ksum launch
// disappears.  Gated on the eight members being co-resident, which holds when
// the whole grid is (the check below is the sufficient one).
static int g_bf16_grp_ksum = 1;   // landed: the group rendezvous is the default
static int g_bf16_grp_calls = 0;
extern "C" void hcu_bf16_gemm_grp_ksum(int v) { g_bf16_grp_ksum = v; }
extern "C" int hcu_bf16_gemm_grp_ksum_calls(void) { return g_bf16_grp_calls; }
extern "C" int hcu_bf16_gemm_grp_ksum_mode(void) { return g_bf16_grp_ksum; }

static int fold_tail_ok(const bf_plan& p, const bf_tail& t);

// (dq) Per-height symbol: each live-row height has its own instantiation and
// pad_m = 192 has two, because the shipped main launch uses the predicate-free
// base form at M == 192 exactly and the edge form at 177..191.  nullptr means
// "this height has no fold symbol", and the caller then keeps the two-launch
// path.
static const void* grp_sym(const bf_plan& p, int M) {
  // (dr) The 128-row tile: same base/edge split as its main launch, and only
  // when the main launch really is the base body (not the p2/slc/ks2 alternates,
  // which the fold does not reproduce).
  if (p.tm == BF16_PREFILL128_TILE) {
    if (p.ks2 || p.p2 || p.slc) return nullptr;
    return (M < p.pad_m) ? (const void*)gemm_kernel_128_bf16_foldeg
                         : (const void*)gemm_kernel_128_bf16_foldg;
  }
  switch (p.pad_m) {
    case 144: return (const void*)gemm_kernel_192_bf16_fold144g;
    case 160: return (const void*)gemm_kernel_192_bf16_fold160g;
    case 176: return (const void*)gemm_kernel_192_bf16_fold176g;
    case 192:
      return (M == BF16_TALL_TILE) ? (const void*)gemm_kernel_192_bf16_fold192g
                                   : (const void*)gemm_kernel_192_bf16_fold192eg;
    default: break;
  }
  return nullptr;
}

// Occupancy of the exact symbol, cached per symbol: the query is per height now,
// and the answer is a property of the instantiation (registers + LDS), not of
// the call.
struct bf_grp_cu { const void* sym; int per_cu; };
static bf_grp_cu g_grp_cu[8] = {{nullptr, 0}, {nullptr, 0}, {nullptr, 0},
                                {nullptr, 0}, {nullptr, 0}, {nullptr, 0},
                                {nullptr, 0}, {nullptr, 0}};
static int g_grp_cus = -1;

static int grp_per_cu(const void* sym, int threads, size_t lds) {
  for (int i = 0; i < 8; ++i)
    if (g_grp_cu[i].sym == sym) return g_grp_cu[i].per_cu;
  int pc = 0, n_ = 0, c_ = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&n_, sym, threads, lds) ==
          hipSuccess && n_ >= 1)
    pc = n_;
  if (g_grp_cus < 0 &&
      hipDeviceGetAttribute(&c_, hipDeviceAttributeMultiprocessorCount, 0) ==
          hipSuccess && c_ >= 1)
    g_grp_cus = c_;
  for (int i = 0; i < 8; ++i)
    if (!g_grp_cu[i].sym) {
      g_grp_cu[i].sym = sym;
      g_grp_cu[i].per_cu = pc;
      break;
    }
  return pc;
}

static int grp_ksum_ok(const bf_plan& p, const bf_tail& t, int M,
                       const void* sym) {
  if (!g_bf16_grp_ksum) return 0;
  if ((p.tm != BF16_TALL_TILE && p.tm != BF16_PREFILL128_TILE) || p.nw != 8 ||
      !sym)
    return 0;
  if (t.n <= 0 || t.split < 2 || t.split > 8) return 0;  // eight per group
  if (t.n % (32 * p.nw)) return 0;
  const int tiles_ = t.n / (32 * p.nw);
  if (tiles_ > 8) return 0;                // g_grp_cnt[]/gen[] are eight deep
  if (t.main_tiles <= 0) return 0;
  if ((long long)tiles_ * t.split > (long long)t.main_tiles) return 0;
  const int per_cu = grp_per_cu(sym, (int)(64 * p.nw), (size_t)p.lds);
  if (per_cu < 2 || g_grp_cus < 1) return 0;
  return (long long)t.main_tiles <= (long long)per_cu * g_grp_cus;
}

static int fold_tail_ok(const bf_plan& p, const bf_tail& t) {
  if (!g_bf16_fold_tail) return 0;
  if (p.tm != BF16_TALL_TILE || p.pad_m != 160 || p.nw != 8) return 0;
  if (t.n <= 0 || t.split < 2 || t.split > BF16_MAX_SPLIT) return 0;
  if (t.n % (32 * p.nw)) return 0;
  const long long chunks = (long long)(t.n / (32 * p.nw)) * t.split;
  return chunks > 0 && chunks <= (long long)t.main_tiles;
}


static int fuse_planes_ok(const bf_plan& p, int M, int N, int K,
                          const dim3& grid, const dim3& blk) {
  if (!g_bf16_fuse_planes || p.tm != BF16_TALL_TILE || p.pad_m != 160) return 0;
  if (p.split != 2 || p.tiles < 1 || p.tiles > 64) return 0;
  static int per_cu = -1, cus = 0;
  if (per_cu < 0) {
    int n_ = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &n_, gemm_kernel_192_bf16_edge160_fused, (int)blk.x,
            (size_t)p.lds) != hipSuccess || n_ < 1) {
      per_cu = 0;
    } else {
      per_cu = n_;
    }
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0) !=
            hipSuccess || cus < 1) {
      per_cu = 0;
    }
  }
  if (per_cu < 2) return 0;                       // the wait needs co-residency
  return (long long)grid.x * grid.y <= (long long)per_cu * cus;
}

extern "C" int hcu_bf16_gemm(void* A, void* B, void* C, float* sa, float* sb,
                             void* wsA, void* wsB, void* wsP, int M, int N,
                             int K, int flags, void* stream_) {
  hipStream_t stream = (hipStream_t)stream_;
  const int g = hcu_bf16_gemm_guard(M, N, K);
  if (g == HCU_BF16_E_SHAPE) return g;
  if (g == HCU_BF16_E_GRID && !(flags & HCU_BF16_FORCE)) return g;
  bf_plan p;
  const int rc = bf_plan_make(M, N, K, &p);
  if (rc) return rc;
  if (!sa || !sb) return HCU_BF16_E_SHAPE;
  bf_tail t;
  const bool two =
      (flags & HCU_BF16_TWO_LAUNCH) && bf_tail_make(p, N, K, &t) == 0;
  if ((p.split > 1 || two) && !wsP) return HCU_BF16_E_SHAPE;
  if (!(flags & HCU_BF16_PRE_A) && !wsA) return HCU_BF16_E_SHAPE;
  if (!(flags & HCU_BF16_PRE_B) && !wsB) return HCU_BF16_E_SHAPE;

  if (!(flags & HCU_BF16_PRE_B))
    // Both routes above the decode ladder pack whole 256-column groups; use the
    // packer that zeroes a last group's high fragment instead of reading past
    // a weight whose N % 256 != 0 (byte-identical when N % 256 == 0).
    pack_b_bf16(B, wsB, sa, sb, M, N, K, p.pad_n, (flags & HCU_BF16_B_NT) != 0,
                p.tm >= BF16_TALL_TILE, stream);
  if (!(flags & HCU_BF16_PRE_A))
    pack_a_bf16(A, wsA, sa, sb, M, N, K, p.pad_m, stream);

  const void* const gsym = two ? grp_sym(p, M) : nullptr;
  if (gsym && grp_ksum_ok(p, t, M, gsym)) {
#define HCU_GRP_LAUNCH(SYM)                                                    \
    do {                                                                       \
      const int rcg_ = set_max_dyn_lds((const void*)SYM);                      \
      if (rcg_) return rcg_;                                                   \
      hipLaunchKernelGGL(SYM, dim3((unsigned)t.main_tiles, 1u),                \
                         dim3((unsigned)(64 * p.nw)), (size_t)p.lds, stream,    \
                         wsA, wsB, C, sa, sb, M, N, K, p.pad_m, p.pad_n >> 8,   \
                         t.main_tiles * p.nw, t.n, t.split, wsP);              \
    } while (0)
    if (p.tm == BF16_PREFILL128_TILE) {
      if (M < p.pad_m) HCU_GRP_LAUNCH(gemm_kernel_128_bf16_foldeg);
      else HCU_GRP_LAUNCH(gemm_kernel_128_bf16_foldg);
    } else {
      switch (p.pad_m) {
        case 144: HCU_GRP_LAUNCH(gemm_kernel_192_bf16_fold144g); break;
        case 160: HCU_GRP_LAUNCH(gemm_kernel_192_bf16_fold160g); break;
        case 176: HCU_GRP_LAUNCH(gemm_kernel_192_bf16_fold176g); break;
        case 192:
          if (M == BF16_TALL_TILE) HCU_GRP_LAUNCH(gemm_kernel_192_bf16_fold192g);
          else HCU_GRP_LAUNCH(gemm_kernel_192_bf16_fold192eg);
          break;
        default: return HCU_BF16_E_SHAPE;
      }
    }
#undef HCU_GRP_LAUNCH
    ++g_bf16_grp_calls;
    ++g_bf16_fold_calls;
  } else if (two && fold_tail_ok(p, t)) {
    const int rcf = set_max_dyn_lds((const void*)gemm_kernel_192_bf16_fold160);
    if (rcf) return rcf;
    hipLaunchKernelGGL(gemm_kernel_192_bf16_fold160,
                       dim3((unsigned)t.main_tiles, 1u),
                       dim3((unsigned)(64 * p.nw)), (size_t)p.lds, stream, wsA,
                       wsB, C, sa, sb, M, N, K, p.pad_m, p.pad_n >> 8,
                       t.main_tiles * p.nw, t.n, t.split, wsP);
    hipLaunchKernelGGL(
        ksum_kernel_192,
        dim3((unsigned)((t.n + 1023) / 1024), (unsigned)M), dim3(128), 0,
        stream, (float*)wsP, (void*)((char*)C + (size_t)(N - t.n) * 2u), sa,
        sb + (N - t.n), M, t.n, N, t.split);
    ++g_bf16_fold_calls;
  } else if (two) {
    bf_plan main_p = p;
    main_p.tiles = t.main_tiles;
    gemm_launch(main_p, wsA, wsB, C, sa, sb, M, N, K, stream);
    if (p.tm == BF16_TALL_TILE) {
      if (gemm_tail_launch_192(p, t, wsA, wsB, wsP, C, sa, sb, M, N, K, stream))
        return HCU_BF16_E_LAUNCH;
    } else {
      if (gemm_tail_launch(p, t, wsA, wsB, wsP, M, K, stream))
        return HCU_BF16_E_LAUNCH;
      hipLaunchKernelGGL(
          ksum_bf16_tail_kernel,
          dim3((unsigned)((t.n + 1023) / 1024), (unsigned)M), dim3(128), 0,
          stream, wsP, (void*)((char*)C + (size_t)(N - t.n) * 2u), M, t.n,
          t.split, N);
    }
  } else if (p.split > 1) {
    const dim3 fgrid((unsigned)p.tiles, (unsigned)p.split);
    const dim3 fblk((unsigned)(64 * p.nw));
    if (fuse_planes_ok(p, M, N, K, fgrid, fblk)) {
      const int rc2 =
          set_max_dyn_lds((const void*)gemm_kernel_192_bf16_edge160_fused);
      if (rc2) return rc2;
      hipLaunchKernelGGL(gemm_kernel_192_bf16_edge160_fused, fgrid, fblk,
                         (size_t)p.lds, stream, wsA, wsB, C, (float*)nullptr,
                         (float*)nullptr, M, N, K, p.pad_m, wsP);
      ++g_bf16_fuse_calls;
    } else {
      gemm_launch(p, wsA, wsB, wsP, nullptr, nullptr, M, N, K, stream);
      hipLaunchKernelGGL(ksum_bf16_kernel,
                         dim3((unsigned)((N + 1023) / 1024), (unsigned)M),
                         dim3(128), 0, stream, wsP, C, M, N, p.split);
    }
  } else {
    gemm_launch(p, wsA, wsB, C, sa, sb, M, N, K, stream);
  }
  const int err = (int)hipGetLastError();
  return err == 0 ? 0 : HCU_BF16_E_LAUNCH;
}

// Overrides (the setters live above bf_plan_make).
extern "C" void hcu_bf16_gemm_split_override(int s) { g_bf16_split_override = s; }
extern "C" void hcu_bf16_gemm_nw_override(int nw) { g_bf16_nw_override = nw; }
extern "C" void hcu_bf16_gemm_lds_override(int b) { g_bf16_lds_override = b; }
extern "C" void hcu_bf16_gemm_p2_override(int v) { g_bf16_p2_override = v; }
extern "C" void hcu_bf16_gemm_ks2_override(int v) { g_bf16_ks2_override = v; }
extern "C" void hcu_bf16_gemm_rs64_override(int v) { g_bf16_rs64_override = v; }
extern "C" void hcu_bf16_gemm_slc_override(int v) { g_bf16_slc_override = v; }
extern "C" void hcu_bf16_gemm_tm128_override(int v) { g_bf16_tm128_override = v; }
extern "C" void hcu_bf16_gemm_tail_split_override(int s) {
  g_bf16_tail_split_override = s;
}
