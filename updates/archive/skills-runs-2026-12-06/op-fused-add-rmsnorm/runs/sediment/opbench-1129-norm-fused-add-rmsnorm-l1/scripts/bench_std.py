"""Official measurement -> results/bench_std.json.

Discipline (all mandated by the task):
  * torch.cuda.Event per iteration; wall clock used ONLY for the separate
    CPU-side-overhead audit, never for the reported latency.
  * 32 MB L2 flush before every timed iteration, outside the event window
    (gfx938 L2 = 8 MB, so 32 MB is 4x over-subscription).
  * warmup iterations discarded.
  * inputs restored before each iteration if the impl mutates them (the aiter
    in-place variant does; the delivered HIP kernel does not — verified).
  * median AND min both recorded; median is what scoring reads, min is the
    jitter-free view.

Usage:  python3 -I scripts/bench_std.py [--iters 50] [--warmup 10]
"""
import argparse
import json
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_add_rmsnorm_hip import fused_add_rmsnorm  # noqa: E402

DEV = "cuda"
DT = torch.bfloat16
H = 4096
EPS = 1e-6
L2_FLUSH_BYTES = 32 * 1024 * 1024
PEAK_ID = "peak_achievable:copy"
PEAK_GBS = 1350.0

SHAPES = [(8192, H)]
# Extra gears so the conclusion is not a single-shape story. Not part of the
# scored comparison; reported separately in report.md.
EXTRA_M = [1, 32, 512, 2048, 16384]


def make_inputs(M, H, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    r = torch.randn(M, H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    w = torch.randn(H, generator=g, device=DEV, dtype=torch.float32).to(DT)
    return x, r, w


def reference(x, r, w, eps=EPS):
    h = x.to(torch.float32) + r.to(torch.float32)
    y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w.to(torch.float32)
    return y.to(DT), h.to(DT)


def ulp_max(a, b):
    ai = a.flatten().view(torch.int16).to(torch.int32)
    bi = b.flatten().view(torch.int16).to(torch.int32)
    return (ai - bi).abs().max().item()


def measure(fn, x, r, w, iters, warmup, l2_bytes=L2_FLUSH_BYTES):
    """Event-timed, L2-flushed, input-restoring loop. Returns stats dict."""
    fb = torch.empty(l2_bytes // 4, dtype=torch.float32, device=DEV)
    x_orig, r_orig = x.clone(), r.clone()

    for _ in range(warmup):
        fn(x, r, w, EPS)
    torch.cuda.synchronize()

    ts = []
    for _ in range(iters):
        # restore inputs outside the timed window (no-op for a pure impl, but
        # required for any impl that writes in place)
        x.copy_(x_orig)
        r.copy_(r_orig)
        fb.zero_()                       # L2 flush, before e1
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        fn(x, r, w, EPS)
        e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))

    ts.sort()
    n = len(ts)
    med = ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])
    return dict(median_ms=med, min_ms=ts[0], max_ms=ts[-1],
                iters=iters, warmup=warmup, l2_flush_bytes=l2_bytes)


def cpu_overhead_us(fn, x, r, w, n=200):
    """Python-side cost of the delivered entry (excludes GPU time)."""
    for _ in range(20):
        fn(x, r, w, EPS)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x, r, w, EPS)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="results/bench_std.json")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    shapes = []
    detail = []
    for M, HH in SHAPES:
        x, r, w = make_inputs(M, HH)
        y_ref, h_ref = reference(x, r, w)
        out, rout = fused_add_rmsnorm(x, r, w, eps=EPS)
        torch.cuda.synchronize()
        uy, ur = ulp_max(out, y_ref), ulp_max(rout, h_ref)

        st = measure(fused_add_rmsnorm, x, r, w, a.iters, a.warmup)
        byts = 4 * M * HH * 2
        rec = {
            "uuid": "pub-8192" if M == 8192 else f"m{M}",
            "axes": {"H": HH, "M": M},
            "median_ms": round(st["median_ms"], 5),
            "min_ms": round(st["min_ms"], 5),
            "iters": st["iters"],
            "warmup": st["warmup"],
            "l2_flush_bytes": st["l2_flush_bytes"],
        }
        shapes.append(rec)
        detail.append(dict(rec, max_ms=st["max_ms"], bytes=byts,
                           gbs_median=byts / st["median_ms"] * 1e-6,
                           gbs_min=byts / st["min_ms"] * 1e-6,
                           ulp_out=uy, ulp_residual_out=ur))

    # extra gears (non-scored) to show the M-dependence honestly
    gears = []
    for M in EXTRA_M:
        x, r, w = make_inputs(M, H)
        y_ref, h_ref = reference(x, r, w)
        out, rout = fused_add_rmsnorm(x, r, w, eps=EPS)
        torch.cuda.synchronize()
        st = measure(fused_add_rmsnorm, x, r, w, a.iters, a.warmup)
        byts = 4 * M * H * 2
        gears.append(dict(M=M, median_ms=round(st["median_ms"], 6),
                          min_ms=round(st["min_ms"], 6),
                          gbs_median=byts / st["median_ms"] * 1e-6,
                          gbs_min=byts / st["min_ms"] * 1e-6,
                          ulp_out=ulp_max(out, y_ref),
                          ulp_residual_out=ulp_max(rout, h_ref)))

    x, r, w = make_inputs(8192, H)
    cpu_us = cpu_overhead_us(fused_add_rmsnorm, x, r, w)
    gpu_ms = detail[0]["median_ms"]

    payload = {
        "task": "norm-fused-add-rmsnorm-l1",
        "shapes": shapes,
        "denominator": {"peak_id": PEAK_ID, "value_gbs": PEAK_GBS},
        "impl": "scripts/fused_add_rmsnorm_hip.py:fused_add_rmsnorm  —  "
                "HIP 单 kernel 寄存器驻留，2 读 2 写全融合（build.sh 编）",
    }
    with open(a.out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    side = dict(
        task=payload["task"],
        environment=dict(
            gpu=torch.cuda.get_device_name(0),
            arch=os.popen("hy-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1").read().strip(),
            torch=torch.__version__, hip=torch.version.hip,
            python=platform.python_version(), host=platform.node(),
        ),
        scored=detail,
        extra_gears=gears,
        cpu_overhead_us=round(cpu_us, 2),
        cpu_overhead_pct_of_gpu=round(cpu_us / (gpu_ms * 1e3) * 100, 1),
        traffic_model=dict(
            formula="4 * M * H * 2 bytes",
            terms=["read x", "read residual", "write out", "write residual_out"],
            note="weight is H elems = 8 KB, L2-resident, excluded",
            m8192_bytes=4 * 8192 * H * 2,
        ),
        t_sol_at_denominator_ms=4 * 8192 * H * 2 / PEAK_GBS / 1e6,
    )
    side_path = os.path.join(os.path.dirname(a.out) or ".", "bench_detail.json")
    with open(side_path, "w") as f:
        json.dump(side, f, indent=2, ensure_ascii=False)

    print(json.dumps(side, indent=2, ensure_ascii=False))
    print("\nwrote", a.out, "and", side_path)


if __name__ == "__main__":
    main()