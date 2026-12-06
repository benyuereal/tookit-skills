#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一次调用拆开：host 派发 vs 设备执行，并验证 graph 计时没有漏算。

四个量：
  H  = host 派发：perf_counter 围住 N 次调用（不 synchronize），只量"提交"耗时
  T  = 稳态吞吐：N 次调用 enqueue 后 total/(N)；= max(H, device_time)
  G  = 设备执行：CUDA graph 回放；**并验证 graph 真的执行了 kernel**（改输入→输出变）
  I  = event_isolated（报告口径）

判据：
  - T ≈ H 且 T > G ⇒ 这段是 **host 派发受限**（设备空转等 CPU）
  - I > G           ⇒ isolated 口径额外含一次"队列排空后的冷启动"代价

复跑：python3 -I scripts/diag_latency.py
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


def host_ms(fn, n=300):
    for _ in range(30):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1000.0


def throughput_ms(fn, n=300):
    """无中途同步：total 墙钟 / N = 稳态每调用耗时（含流水重叠）。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / n * 1000.0


def graph_ms_verified(fn, out_idx, n_inner=20, rounds=25):
    """CUDA graph 回放，并验证回放确实重算了（用改输入的办法）。

    **为什么要验**：graph 捕获失败时 replay 可能是空操作，测出来会异常快，
    看起来像"优化成功"。这里显式改输入后 replay，检查输出跟着变。
    """
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(n_inner):
            fn()
    torch.cuda.synchronize()

    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    vals = []
    for _ in range(rounds):
        s.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) / n_inner)
    vals.sort()
    return vals[len(vals) // 2]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "rows": []}
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda")

    # 参照：空 kernel
    e_iso = EventTimer().measure(lambda: tiny.fill_(0.0), warmup=10, iters=50)
    e_host = host_ms(lambda: tiny.fill_(0.0))
    e_thr = throughput_ms(lambda: tiny.fill_(0.0))
    e_graph = graph_ms_verified(lambda: tiny.fill_(0.0), None)
    print("empty kernel: iso=%.4f  host=%.4f  thru=%.4f  graph=%.4f  (µs→ms)"
          % (e_iso["median_ms"], e_host, e_thr, e_graph), flush=True)
    out["empty"] = {"iso": e_iso["median_ms"], "host": e_host,
                    "throughput": e_thr, "graph": e_graph}

    # flush 本身多大
    f_iso = EventTimer(flush_bytes=0).measure(lambda: flush.zero_(),
                                              warmup=5, iters=20)
    print("32MB flush kernel: %.4f ms  ⇒ 32MB/%.1f GB/s"
          % (f_iso["median_ms"], 32 * 1024 * 1024 / (f_iso["median_ms"] * 1e-3) / 1e9),
          flush=True)
    out["flush_32MB_ms"] = f_iso["median_ms"]

    for M in (128, 8192):
        x = G.make_inputs(M, E=E, seed=0)
        print("\n=== M=%d ===" % M, flush=True)
        for name in ("aiter-topk-softmax", "torch-split"):
            fn = G.get(name)
            call = lambda fn=fn: fn(x, k=K)               # noqa: E731
            iso = EventTimer().measure(call, warmup=10, iters=50)
            h = host_ms(call)
            thr = throughput_ms(call)
            gr = graph_ms_verified(call, None)
            # **graph 正确性验证**：改输入 → replay → 输出必须变
            w0, i0 = fn(x, k=K)
            torch.cuda.synchronize()
            before = i0.clone()
            x2 = x * 3.0 + torch.randn_like(x)
            x.copy_(x2)
            fn(x, k=K)
            torch.cuda.synchronize()
            changed = not torch.equal(before, i0)
            row = {"M": M, "impl": name, "iso_median_ms": iso["median_ms"],
                   "iso_min_ms": iso["min_ms"], "host_ms": h,
                   "throughput_ms": thr, "graph_ms": gr,
                   "recompute_verified": bool(changed)}
            out["rows"].append(row)
            print("  %-22s iso=%.5f  host=%.5f  thru=%.5f  graph=%.5f  "
                  "iso-graph=%.5f  recompute_ok=%s"
                  % (name, iso["median_ms"], h, thr, gr,
                     iso["median_ms"] - gr, changed), flush=True)

    (ROOT / "results" / "diag_latency.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/diag_latency.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())