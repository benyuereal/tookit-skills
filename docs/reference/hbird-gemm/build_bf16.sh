#!/bin/bash
set -e
# The bf16 shipping library: the four decode tile sources (32/64/128/192 rows),
# the aux pack/ksum file, the runtime-shaped prefill kernel, the shape-locked
# 8192^3 kernel, the prefill B pack, and the host dispatch -- one entry
# (hcu_bf16_gemm), one .so.  Same compiler and flags as scripts/build.sh, which
# this wraps so the two precisions cannot drift apart.
#
#   scripts/build_bf16.sh                 -> build/bf16_ship.so
#   plugins/hbird_ops.py looks for build/bf16_ship.so (or HBIRD_GEMM_BF16_SO)
#
# Shape routing (src/dispatch_bf16.cpp): M <= 128 keeps the decode ladder
# (32/64/128 rows, split-K allowed); M in (128, 192] runs the 192-row tile,
# with split-K or the balanced two-launch grid, and falls through to the
# prefill route for a shape its guard refuses; M in (192, 8192] runs the
# 256-row prefill kernel, except the exact 8192^3 cell which keeps
# gemm_kernel_8192_bf16.  Every M route reads the same packed-B layout, so one
# packed copy serves every M.
#
# Rebuilding from these sources reproduces the shipped bytes' *behaviour*: the
# fp64 reference and the split/unsplit outputs are bit-identical, which is the
# check the ledger quotes; the prefill kernel is additionally bit-exact against
# the locked 8192^3 kernel at that shape.
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
out="${1:-$root/build/bf16_ship.so}"
exec "$here/build.sh" \
  "$root/kernels/decode32_bf16.hip" \
  "$root/kernels/decode64_bf16.hip" \
  "$root/kernels/decode128_bf16.hip" \
  "$root/kernels/decode192_bf16.hip" \
  "$root/kernels/glue_bf16.hip" \
  "$root/kernels/prefill_bf16.hip" \
  "$root/kernels/prefill128_bf16.hip" \
  "$root/kernels/prefill8192_bf16.hip" \
  "$root/kernels/glue_bf16_prefill.hip" \
  "$root/src/dispatch_bf16.cpp" \
  "$out"
