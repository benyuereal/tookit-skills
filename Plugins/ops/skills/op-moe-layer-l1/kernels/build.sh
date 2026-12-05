#!/usr/bin/env bash
# HIP 实现构建脚本（**强制 HIP 通道**，业主 2026-12-05 指示）
#
# 参考实现在 /workspace/hbird-gemm（业主指定）：
#   · 编译器/flags：/workspace/hbird-gemm/scripts/build.sh（同一套 aicc + -mllvm，
#     这些 flag 是测量的一部分，不要换 compiler 自己攒）
#   · bf16 多 kernel 打包：/workspace/hbird-gemm/scripts/build_bf16.sh
#   · grouped GEMM 范例：/workspace/hbird-gemm/grouped/kernels/grouped_fp8.hip
#                        + grouped/src/grouped_host.cpp（host 侧 dispatch 模式）
#   · host dispatch 范例：/workspace/hbird-gemm/src/dispatch_bf16.cpp
#   · MMAC/LDS 模板：/workspace/hbird-gemm/third_party/tl_templates
#
# 用法：
#   bash kernels/build.sh                # 默认编译 moe_ops.cpp -> libmoe_ops.so
#   SRC=a.cpp,b.cpp bash kernels/build.sh  # 多个源码链接成一个 .so
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${ARCH:-gfx938}"                       # 本机 DCU：gfx938 / BW1101
OUT="${OUT:-libmoe_ops.so}"
if [ -n "${SRC:-}" ]; then
  IFS=',' read -r -a SRC_ARR <<< "$SRC"
else
  SRC_ARR=(moe_ops.cpp)
fi
# -suppport-768-vgprs=true 与驻留直接相关（本卡 768-VGPR 模式 = 2 CTA/CU 的来源）
echo "[build] aicc -O3 --offload-arch=${ARCH} -fPIC --shared ${SRC_ARR[*]} -> ${OUT}"
/opt/dtk/bin/aicc -O3 --offload-arch="${ARCH}" -fPIC --shared \
  -mllvm=-enable-latency-hack=true \
  -mllvm=-mmac-latency=5 \
  -mllvm=-ds-load-store-latency=6 \
  -mllvm=-disable-machine-sink=True \
  -mllvm=-check-valu-data-forward-hazards=0 \
  -mllvm=-disable-cluster-lds-memops=true \
  -mllvm=-amdgpu-disable-backoff-barrier=false \
  -mllvm=-support-768-vgprs=true \
  -mllvm=-hcu-update-wait-by-reverse-search=true \
  -mllvm=-hcu-pre-emit-load-store-opt=false \
  -I. -I/workspace/hbird-gemm/third_party \
  "${SRC_ARR[@]}" -o "${OUT}"
echo "[build] ok: $(ls -l "${OUT}")"
