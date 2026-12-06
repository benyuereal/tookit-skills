#!/usr/bin/env bash
# Build the delivered kernel. Idempotent; safe to run before every benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
hipcc -O3 --offload-arch=gfx938 -fPIC -shared \
      kernels/fa_rms_final.hip -o build/fa_rms_final.so
echo "built build/fa_rms_final.so"