"""M-gear sweep for the delivered kernel — the "don't report only the best shape"
requirement.

Same timing discipline as bench_std.py (GPU event, per-iteration, L2 flushed,
warmup discarded). Achieved bandwidth is computed against the 4-pass traffic
model, and against the measured streaming floor for the *same* footprint so
we can tell "kernel is short of the pattern ceiling" from "the shape is too
small to saturate HBM".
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
PEAK = 1350.0
GEARS = [1, 32, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def make(M, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    r = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    w = torch.randn(H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    return x, r, w


def batched(call, n=20, reps=10, warmup=5):
    """Kernel-body time: N launches inside one event pair, T_cpu amortized.

    event_isolated == T_cpu_launch + T_kernel (the launch gap is inside the
    event window when the queue is empty). At small M the kernel is ~20 us and
    a 13 us Python entry becomes the dominant term, so the isolated reading
    stops describing the kernel. batched separates the two.
    """
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)
    out = []
    for _ in range(reps):
        fb.zero_()
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        for _ in range(n):
            call()
        e2.record()
        torch.cuda.synchronize()
        out.append(e1.elapsed_time(e2) / n)
    out.sort()
    m = len(out)
    return out[m // 2]


def measure(call, iters=50, warmup=10, fb=None):
    if fb is None:
        fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        fb.zero_()
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        call()
        e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))
    ts.sort()
    n = len(ts)
    return (ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])), ts[0]


# streaming floor probe for the same footprint
P, SZ = ctypes.c_void_p, ctypes.c_size_t
_so = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "build", "stream_probe2.so")
_s = ctypes.CDLL(_so).s2r2w_launch
_s.restype = None
_s.argtypes = [P, P, P, P, SZ, ctypes.c_int]
fb = torch.empty(L2 // 4, dtype=torch.float32, device=DEV)

rows = []
for M in GEARS:
    x, r, w = make(M)
    byts = 4 * M * H * 2
    y = torch.empty_like(x)
    ro = torch.empty_like(r)
    med, mn = measure(lambda: fused_add_rmsnorm(x, r, w, eps=EPS))
    body = batched(lambda: fused_add_rmsnorm(x, r, w, eps=EPS))
    # floor: pure streaming, same 2R:2W pattern and same tensor footprint
    flo, flomin = measure(lambda: _s(x.data_ptr(), r.data_ptr(), y.data_ptr(),
                                     ro.data_ptr(), M * H * 2, 1), fb=fb, iters=30)
    fbody = batched(lambda: _s(x.data_ptr(), r.data_ptr(), y.data_ptr(),
                               ro.data_ptr(), M * H * 2, 1))
    g = byts / med * 1e-6
    gb = byts / body * 1e-6
    gf = byts / fbody * 1e-6
    rows.append(dict(M=M, median_ms=round(med, 6), min_ms=round(mn, 6),
                     body_ms=round(body, 6),
                     gbs=round(g, 1), body_gbs=round(gb, 1),
                     pct_of_1350=round(g / PEAK * 100, 1),
                     body_pct_of_1350=round(gb / PEAK * 100, 1),
                     floor_ms=round(flo, 6), floor_body_ms=round(fbody, 6),
                     floor_gbs=round(gf, 1),
                     body_vs_floor_pct=round(body / fbody * 100, 1)))
    print("M=%6d  iso=%.6f (%.1f%%)  body=%.6f (%.1f%%)  floor_body=%.6f"
          "  -> body/floor=%.1f%%  implied T_cpu=%.1f us"
          % (M, med, g / PEAK * 100, body, gb / PEAK * 100, fbody,
             body / fbody * 100, (med - body) * 1e3))

json.dump(rows, open("results/gears.json", "w"), indent=2)