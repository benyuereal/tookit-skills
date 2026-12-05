#!/usr/bin/env bash
# HIP 实现构建脚本（**强制 HIP 通道**，业主 2026-12-05 指示）
#
# 用法：bash kernels/build.sh
# 产物：kernels/libmoe_ops.so（由 _common.py 里 hip 变体 ctypes 加载）
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${ARCH:-gfx938}"          # 本机 DCU：gfx938 / BW1101
SRC="${SRC:-moe_ops.cpp}"
OUT="${OUT:-libmoe_ops.so}"
echo "[build] hipcc -O3 --offload-arch=${ARCH} -fPIC -shared ${SRC} -> ${OUT}"
hipcc -O3 --offload-arch="${ARCH}" -fPIC -shared "${SRC}" -o "${OUT}" \
      -I. -I/opt/dtk/include $(pkg-config --cflags hip 2>/dev/null || true)
echo "[build] ok: $(ls -l "${OUT}")"
