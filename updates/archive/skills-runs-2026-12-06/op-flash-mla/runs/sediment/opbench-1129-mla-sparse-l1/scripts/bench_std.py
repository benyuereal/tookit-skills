"""Official measurement -> results/bench_std.json  (+ results/bench_detail.json).

Measurement discipline (all mandated by the task):
  * torch.cuda.Event per iteration. Wall clock is used ONLY for the separate
    CPU-side-overhead audit, never for a reported latency.
  * 32 MB L2 flush before every timed iteration, outside the event window.
    gfx938 L2 = 8 MB (torch reports L2_cache_size=8388608), so 32 MB is 4x
    over-subscription.
  * `warmup` iterations dropped before timing.
  * `indices` is restored from a pristine copy before each timed iteration,
    because flash_mla >= 1.2.0 normalises indices in place **when its sort
    heuristic fires** (topk==2048 & H<=16). At the scored topk=256 that
    heuristic does not fire and nothing is mutated (verified in
    scripts/probe_raw.py), but the restore is unconditional so the number does
    not silently depend on that branch.
  * median AND min recorded; median is what scoring reads, min is the
    jitter-free view.

Axes are pinned to the task's scoring table verbatim. Anything else is
reported under `extra_gears` and explicitly NOT part of the scored comparison.

Usage:
    python3 -I scripts/bench_std.py [--iters 50] [--warmup 10] [--out results/bench_std.json]
"""
import argparse
import json
import math
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sparse_mla_fwd import sparse_mla_fwd  # noqa: E402

DEV = "cuda"
DT = torch.bfloat16
L2_FLUSH_BYTES = 32 * 1024 * 1024
PEAK_ID = "peak_achievable:read"
PEAK_GBS = 1870.0
T_BASELINE_MS = 0.36653          # task-provided baseline
T_SOL_MS = 0.17046               # task-provided lower bound

# --- scored shapes: axes copied verbatim from the task table -----------------
SHAPES = [
    ("pub-S512",  dict(H=16, SKV=8192, TOPK=256, D=576, KVG=1, DV=512, S=512)),
    ("pub-S2048", dict(H=16, SKV=8192, TOPK=256, D=576, KVG=1, DV=512, S=2048)),
]

# --- extra gears: NOT scored, reported separately to show the S scaling ------
EXTRA_S = [1, 16, 128, 1024, 4096]


def make_inputs(p, seed=0):
    """q/kv/indices with a production-style index pool.

    Every row draws `TOPK` *distinct* random rows out of the whole `SKV` pool
    (no window, no growth-with-t), so the working set is the full 9 MiB KV
    table rather than a hot slice that L2 would hand over for free. With
    SKV=8192 and S*TOPK >= 8192 the union of all rows' picks covers the pool.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    S, H, SKV, TOPK, D, KVG = p["S"], p["H"], p["SKV"], p["TOPK"], p["D"], p["KVG"]
    q = torch.randn((S, H, D), generator=g, device=DEV, dtype=torch.float32).to(DT)
    kv = torch.randn((SKV, KVG, D), generator=g, device=DEV, dtype=torch.float32).to(DT)
    idx = torch.empty((S, KVG, TOPK), dtype=torch.int32, device=DEV)
    for t in range(S):
        for gidx in range(KVG):
            idx[t, gidx] = torch.randperm(SKV, generator=g, device=DEV)[:TOPK].to(torch.int32)
    return q, kv, idx.contiguous()


def ulp_stats(a, b):
    """max / mean ULP distance between two bf16 tensors (sign-magnitude aware)."""
    ai = a.contiguous().view(torch.int16).to(torch.int64)
    bi = b.contiguous().view(torch.int16).to(torch.int64)

    def mono(x):
        return torch.where(x < 0, -(x & 0x7FFF), x)

    d = (mono(ai) - mono(bi)).abs().float()
    return d.max().item(), d.mean().item()


def measure(fn, q, kv, idx, iters, warmup, l2_bytes=L2_FLUSH_BYTES):
    """Event-timed, L2-flushed, input-restoring loop. Returns a stats dict."""
    fb = torch.empty(l2_bytes // 4, dtype=torch.float32, device=DEV)
    idx_orig = idx.clone()

    for _ in range(warmup):
        fn(q, kv, idx)
    torch.cuda.synchronize()

    ts = []
    for _ in range(iters):
        if not torch.equal(idx, idx_orig):     # cheap: only true if an impl sorted in place
            idx.copy_(idx_orig)
        fb.zero_()                             # L2 flush, outside the event window
        e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True)
        e1.record()
        fn(q, kv, idx)
        e2.record()
        torch.cuda.synchronize()
        ts.append(e1.elapsed_time(e2))

    ts.sort()
    n = len(ts)
    med = ts[n // 2] if n % 2 else 0.5 * (ts[n // 2 - 1] + ts[n // 2])
    return dict(median_ms=med, min_ms=ts[0], max_ms=ts[-1],
                iters=iters, warmup=warmup, l2_flush_bytes=l2_bytes)


def cpu_overhead_us(fn, q, kv, idx, n=200):
    """Python-side cost of the delivered entry (GPU async, so this is launch cost)."""
    for _ in range(20):
        fn(q, kv, idx)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(q, kv, idx)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


# --- traffic model ----------------------------------------------------------
def traffic_bytes(p, effective_topk=None):
    """Bytes this op must move, and the reason each term is there.

    The op is a gather: which KV rows are touched is decided entirely by
    `indices`, so the KV term is counted per (query, slot) pair, i.e.
    S * TOPK * 576 * 2B, NOT H * S * TOPK * 576 * 2B. All H heads of one query
    row read the *same* TOPK rows (indices has kv_group=1), and the kernel
    reuses them across heads inside one CTA -- that cross-head reuse is exactly
    what makes sparse MLA bandwidth-shaped rather than compute-shaped. Charging
    the KV read H times would overstate the traffic 16x.

    KV is read once per slot at 576 wide because the same load feeds both the
    score (all 576 dims) and the output (first 512 dims). It is NOT re-read at
    512: the 512-wide part of a gathered row is already in registers/LDS from
    the score pass.
    """
    S, H, SKV, TOPK, D, DV = p["S"], p["H"], p["SKV"], p["TOPK"], p["D"], p["DV"]
    k = TOPK if effective_topk is None else effective_topk
    terms = {
        "q":       S * H * D * 2,        # every q element is read
        "kv":      S * k * D * 2,        # gathered rows, once, at full 576 width
        "indices": S * 1 * TOPK * 4,     # int32, whole row read regardless of padding
        "out":     S * H * DV * 2,       # every out element is written
    }
    return sum(terms.values()), terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="results/bench_std.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    shapes, detail = [], []
    for uuid, p in SHAPES:
        q, kv, idx = make_inputs(p)
        out = sparse_mla_fwd(q, kv, idx)
        torch.cuda.synchronize()
        assert tuple(out.shape) == (p["S"], p["H"], p["DV"]), out.shape
        assert out.dtype == DT, out.dtype

        st = measure(sparse_mla_fwd, q, kv, idx, a.iters, a.warmup)
        byts, terms = traffic_bytes(p)
        rec = {
            "uuid": uuid,
            "axes": {k: p[k] for k in ("H", "SKV", "TOPK", "D", "KVG", "DV", "S")},
            "median_ms": round(st["median_ms"], 5),
            "min_ms": round(st["min_ms"], 5),
            "iters": st["iters"],
            "warmup": st["warmup"],
            "l2_flush_bytes": st["l2_flush_bytes"],
        }
        shapes.append(rec)
        detail.append(dict(
            rec, max_ms=st["max_ms"],
            traffic_bytes=byts,
            traffic_terms={k: v for k, v in terms.items()},
            gbs_median=byts / st["median_ms"] * 1e-6,
            gbs_min=byts / st["min_ms"] * 1e-6,
            t_sol_ms_at_1870=byts / PEAK_GBS / 1e6,
            achievement_vs_1870=byts / st["median_ms"] * 1e-6 / PEAK_GBS,
            speedup_vs_t_b=T_BASELINE_MS / st["median_ms"],
        ))

    # extra gears: same axes except S.  Not part of the scored comparison.
    gears = []
    for S in EXTRA_S:
        p = dict(SHAPES[0][1], S=S)
        q, kv, idx = make_inputs(p)
        st = measure(sparse_mla_fwd, q, kv, idx, a.iters, a.warmup)
        byts, _ = traffic_bytes(p)
        gears.append(dict(S=S, median_ms=round(st["median_ms"], 6), min_ms=round(st["min_ms"], 6),
                          traffic_bytes=byts,
                          gbs_median=round(byts / st["median_ms"] * 1e-6, 1),
                          achievement_vs_1870=round(byts / st["median_ms"] * 1e-6 / PEAK_GBS, 4)))

    q, kv, idx = make_inputs(SHAPES[1][1])
    cpu_us = cpu_overhead_us(sparse_mla_fwd, q, kv, idx)
    gpu_us = next(d["median_ms"] for d in detail if d["uuid"] == "pub-S2048") * 1e3

    payload = {
        "task": "mla-sparse-l1",
        "shapes": shapes,
        "denominator": {"peak_id": PEAK_ID, "value_gbs": PEAK_GBS},
        "impl": "scripts/sparse_mla_fwd.py:sparse_mla_fwd  —  flash_mla 1.2.0 AOT asm "
                "sparse_prefill_fwd（bf16 KV 直读，无 gather 物化）",
    }
    with open(a.out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    side = dict(
        task=payload["task"],
        environment=dict(
            gpu=torch.cuda.get_device_name(0),
            arch=torch.cuda.get_device_properties(0).gcnArchName,
            cu_count=torch.cuda.get_device_properties(0).multi_processor_count,
            l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size,
            torch=torch.__version__, hip=torch.version.hip,
            python=platform.python_version(), host=platform.node(),
            visible_devices=os.environ.get("HIP_VISIBLE_DEVICES")
            or os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
        library=dict(
            package="flash_mla", version=__import__("flash_mla").__version__,
            entry="flash_mla.flash_mla_sparse_fwd -> flash_mla.cuda.sparse_prefill_fwd",
            c_so="flash_mla/cuda.cpython-310-x86_64-linux-gnu.so",
        ),
        scored=detail,
        extra_gears=gears,
        cpu_overhead_us=round(cpu_us, 2),
        cpu_overhead_pct_of_gpu=round(cpu_us / gpu_us * 100, 1),
        baseline_ms=T_BASELINE_MS,
        t_sol_ms=T_SOL_MS,
    )
    side_path = os.path.join(os.path.dirname(a.out) or ".", "bench_detail.json")
    with open(side_path, "w") as f:
        json.dump(side, f, indent=2, ensure_ascii=False)

    print(json.dumps(side, indent=2, ensure_ascii=False))
    print("\nwrote", a.out, "and", side_path)


if __name__ == "__main__":
    main()