#!/usr/bin/env bash
# HIP 实现构建脚本（**强制 HIP 通道**，业主 2026-12-05 指示）
#
# 参考实现在 /workspace/hbird-gemm（业主指定）：
#   · 编译器/flags：/workspace/hbird-gemm/scripts/build.sh（同一套 aicc + -mllvm）
#   · grouped GEMM 范例：/workspace/hbird-gemm/grouped/kernels/grouped_fp8.hip
#                        + grouped/src/grouped_host.cpp
#   · bf16 多 kernel 打包：/workspace/hbird-gemm/scripts/build_bf16.sh
#   · host dispatch：/workspace/hbird-gemm/src/dispatch_bf16.cpp
#   · MMAC/LDS 模板：/workspace/hbird-gemm/third_party/tl_templates
#
# 用法（路径相对**调用时的 cwd**，默认在 kernels/ 下）：
#   bash kernels/build.sh
#   bash kernels/build.sh SRC=kernels/gen/moe_ops_gen.cpp OUT=kernels/gen/libmoe_gen.so
#   SRC=a.cpp,b.cpp bash kernels/build.sh     # 多源码链接成一个 .so
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH="${ARCH:-gfx938}"                       # 本机 DCU：gfx938 / BW1101
OUT="${OUT:-kernels/libmoe_ops.so}"
if [ -n "${SRC:-}" ]; then
  IFS=',' read -r -a SRC_ARR <<< "$SRC"
else
  SRC_ARR=("$HERE/moe_ops.cpp")
fi
# -support-768-vgprs=true 与驻留直接相关（本卡 768-VGPR 模式 = 2 CTA/CU 的来源）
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
  -I"$HERE" -I/workspace/hbird-gemm/third_party \
  "${SRC_ARR[@]}" -o "${OUT}"
echo "[build] ok: $(ls -l "${OUT}")"
