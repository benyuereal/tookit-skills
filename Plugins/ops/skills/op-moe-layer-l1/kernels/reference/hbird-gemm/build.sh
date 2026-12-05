#!/bin/bash
set -e
# usage: scripts/build.sh <src...> <out.so>   (several sources link into one .so;
#        the shipping combination is kernels/prefill256_fp8.hip
#        kernels/prefill8192_fp8.hip kernels/decode{16,32,64,128,128w}_fp8.hip
#        src/dispatch.cpp -- one entry, hcu_fp8_gemm)
#
# The MMAC/LDS helpers come from third_party/tl_templates (vendored, see
# third_party/PROVENANCE.md). Set EXTRA_INC=<path>/src to build against a live
# tilelang-hygon tree instead, e.g. while the two diverge on purpose.
OBJ="${!#}"
SRC=("${@:1:$#-1}")
/opt/dtk/bin/aicc -O3 --offload-arch=gfx938 -fPIC --shared \
 -mllvm=-enable-latency-hack=true -mllvm=-mmac-latency=5 -mllvm=-ds-load-store-latency=6 \
 -mllvm=-disable-machine-sink=True -mllvm=-check-valu-data-forward-hazards=0 \
 -mllvm=-disable-cluster-lds-memops=true -mllvm=-amdgpu-disable-backoff-barrier=false \
 -mllvm=-support-768-vgprs=true -mllvm=-hcu-update-wait-by-reverse-search=true \
 -mllvm=-hcu-pre-emit-load-store-opt=false \
 $EXTRA -I$(cd "$(dirname "$0")/.." && pwd)/third_party ${EXTRA_INC:+-I$EXTRA_INC} \
 "${SRC[@]}" -o "$OBJ"
