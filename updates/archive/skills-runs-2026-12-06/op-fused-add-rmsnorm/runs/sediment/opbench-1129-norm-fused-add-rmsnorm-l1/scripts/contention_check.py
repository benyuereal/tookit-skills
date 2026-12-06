"""Load-robust measurement: alternate kernel vs streaming floor in one process.

Absolute latency on this machine drifts by ~5% depending on what the other
arms are doing (several harness.launch processes share the node). The *ratio*
kernel/floor taken from interleaved measurements in the same process is
insensitive to that drift, which is why it is the number to trust for
"how much headroom is left".

Reports both: the absolute pair (for transparency about the current load) and
the interleaved ratio (the stable claim).
"""
import ctypes
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_add_rmsnorm_hip import fused_add_rmsnorm  # noqa: E402

DEV, DT, H, EPS = "cuda", torch.bfloat16, 4096, 1e-6
L2 = 32 * 1024 * 1024
M = 8192
BYTS = 4 * M * H * 2
PEAK = 1350.0

P, SZ, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
_so = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "build", "stream_probe2.so")
_s = ctypes.CDLL(_so).s2r2w_launch
_s.restype = None
_s.argtypes = [P, P, P, P, SZ, I]

g = torch.Generator(device=DEV).manual_seed(0)
x = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
r = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
w = torch.randn(H, generator=g, device=DEV, dtype=torch.float32).to(DT)
y = torch.empty_like(x)
ro = torch.empty_like(r)
fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)

kern = lambda: fused_add_rmsnorm(x, r, w, eps=EPS)
floo = lambda: _s(x.data_ptr(), r.data_ptr(), y.data_ptr(), ro.data_ptr(), M * H * 2, 1)


def one(call):
    fb.zero_()
    e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
    e1.record()
    call()
    e2.record()
    torch.cuda.synchronize()
    return e1.elapsed_time(e2)


for c in (kern, floo):
    for _ in range(15):
        c()
torch.cuda.synchronize()

# interleaved: kernel, floor, kernel, floor, ... so any drift hits both equally
ks, fs = [], []
for _ in range(60):
    ks.append(one(kern))
    fs.append(one(floo))

ks.sort(); fs.sort()
n = len(ks)
km = ks[n // 2] if n % 2 else 0.5 * (ks[n // 2 - 1] + ks[n // 2])
fm = fs[n // 2] if n % 2 else 0.5 * (fs[n // 2 - 1] + fs[n // 2])

print("interleaved, same process, 60 pairs at M=8192 (%d B, 4 passes):" % BYTS)
print("  kernel  median %.6f ms  min %.6f  -> %.1f GB/s  (%.1f%% of 1350)"
      % (km, ks[0], BYTS / km * 1e-6, BYTS / km * 1e-6 / PEAK * 100))
print("  floor   median %.6f ms  min %.6f  -> %.1f GB/s  (%.1f%% of 1350)"
      % (fm, fs[0], BYTS / fm * 1e-6, BYTS / fm * 1e-6 / PEAK * 100))
print("  kernel / floor = %.4f  -> %.1f%% of the streaming floor"
      % (km / fm, km / fm * 100))
print("  kernel / floor (min) = %.4f" % (ks[0] / fs[0]))

# how much does the environment move the absolute number?
print("\nload sensitivity: same pair, three separate passes")
for p in range(3):
    a = [one(kern) for _ in range(20)]
    b = [one(floo) for _ in range(20)]
    a.sort(); b.sort()
    print("  pass%d kernel %.6f  floor %.6f  ratio %.4f"
          % (p + 1, a[len(a) // 2], b[len(b) // 2], a[len(a) // 2] / b[len(b) // 2]))

json.dump({"M": M, "bytes": BYTS, "kernel_median_ms": km, "kernel_min_ms": ks[0],
           "floor_median_ms": fm, "floor_min_ms": fs[0],
           "ratio": km / fm, "ratio_min": ks[0] / fs[0],
           "kernel_gbs": BYTS / km * 1e-6, "floor_gbs": BYTS / fm * 1e-6,
           "pct_of_1350": BYTS / km * 1e-6 / PEAK * 100},
          open("results/contention_check.json", "w"), indent=2)