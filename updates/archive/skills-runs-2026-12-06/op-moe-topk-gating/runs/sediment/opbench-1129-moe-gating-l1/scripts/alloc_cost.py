#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""输出 buffer 分配策略值多少：缓存 vs 每次新分配。

背景：卡里 `_common.impl_aiter` 每次调用 `torch.empty` 三个输出张量，
`scripts/gating_impl.gating_topk_softmax` 缓存它们。同协议下前者报 42 µs、
后者报 20 µs —— 这个差必须归因，否则"选了哪个实现"就是笔糊涂账。

三种策略：
  cached       : 按 (M,k,device) 缓存（gating_impl 的做法）
  alloc3       : 每次 torch.empty 三个（_common 的做法）
  alloc_view   : 一次分配再加 view/slice（减少 allocator 调用次数）

对每个策略量：GPU event（iso）+ CPU 侧发射时间。判据：
  若 GPU 时间差 ≈ CPU 时间差 ⇒ 差额是主机侧分配，不是 kernel 变慢。

复跑：python3 -I scripts/alloc_cost.py
"""
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

E, K = 64, 8


def host_us(fn, n=800):
    for _ in range(200):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def main():
    import aiter
    op = aiter.topk_softmax
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}
    cache = {}

    for M in (128, 8192):
        x = G.make_inputs(M, E=E, seed=0)

        def cached(x=x, M=M):
            b = cache.get(M)
            if b is None:
                b = (torch.empty(M, K, dtype=torch.float32, device="cuda"),
                     torch.empty(M, K, dtype=torch.int32, device="cuda"),
                     torch.empty(M, K, dtype=torch.int32, device="cuda"))
                cache[M] = b
            op(b[0], b[1], b[2], x, False)
            return b[0], b[1]

        def alloc3(x=x, M=M):
            w = torch.empty(M, K, dtype=torch.float32, device="cuda")
            i = torch.empty(M, K, dtype=torch.int32, device="cuda")
            t = torch.empty(M, K, dtype=torch.int32, device="cuda")
            op(w, i, t, x, False)
            return w, i

        def alloc_view(x=x, M=M):
            big = torch.empty(M * K * 3, dtype=torch.float32, device="cuda")
            w = big[: M * K].view(M, K)
            i = big[M * K: 2 * M * K].view(M, K).to(torch.int32)
            t = big[2 * M * K:].view(M, K).to(torch.int32)
            op(w, i, t, x, False)
            return w, i

        print("\n=== M=%d ===" % M, flush=True)
        tier = {}
        for name, fn in (("cached", cached), ("alloc3", alloc3),
                         ("alloc_view", alloc_view)):
            st = EventTimer().measure(fn, warmup=10, iters=40)
            h = host_us(fn)
            tier[name] = {"iso_median_ms": st["median_ms"],
                          "iso_min_ms": st["min_ms"], "host_us": h}
            print("  %-12s iso=%.5f ms  min=%.5f  host=%.2f µs"
                  % (name, st["median_ms"], st["min_ms"], h), flush=True)
        d_iso = (tier["alloc3"]["iso_median_ms"] - tier["cached"]["iso_median_ms"]) * 1000
        d_host = tier["alloc3"]["host_us"] - tier["cached"]["host_us"]
        tier["alloc3_minus_cached"] = {"iso_us": d_iso, "host_us": d_host,
                                       "explained_pct": (d_host / d_iso * 100
                                                         if d_iso else None)}
        print("  ⇒ alloc3 − cached: GPU %.2f µs, CPU %.2f µs  ⇒ 主机侧可解释 %.0f%%"
              % (d_iso, d_host, (d_host / d_iso * 100) if d_iso else 0), flush=True)
        out["tiers"]["M%d" % M] = tier
        del x

    (ROOT / "results" / "alloc_cost.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/alloc_cost.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())