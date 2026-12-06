#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""地板归因：把「一次调用的耗时」拆成 launch 固定代价 + kernel 本体的设备时间。

四种量法，互为交叉验证：

  A. event_isolated（报告主口径）      —— 一次调用一对 event
  B. back_to_back N 次 / N            —— 摊销掉一次性的主机提交，但含流水重叠
  C. CUDA graph 捕获后回放            —— **设备侧纯粹执行时间**（无 Python/派发）
  D. 空 kernel 的 C 对照              —— launch 的纯设备代价

判据（谁支配耗时）：
  - 若 C(aiter) ≈ C(empty)            ⇒ 设备时间由 kernel 的固定启动代价支配
  - 若 A(aiter) − C(aiter) ≈ CPU 侧提交时间  ⇒ 剩下的都是主机侧派发

复跑：python3 -I scripts/floor_analysis.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

TIERS = [("pub-decode-128", 128), ("pub-prefill-8192", 8192),
         ("extra-M64", 64), ("extra-M2048", 2048)]
E, K = 64, 8
WARMUP, ITERS = 10, 50


def _b2b_ms(fn, n_inner=50, rounds=20, warmup=3):
    """back_to_back：一个 event 对围住 n_inner 次调用，除以 n_inner。

    **口径不同，不可与 event_isolated 直接相减**（流水会重叠）。
    只用来判断「摊销后是否显著低于 event_isolated」。
    """
    t = EventTimer()
    for _ in range(warmup):
        for _ in range(n_inner):
            fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    vals = []
    for _ in range(rounds):
        t._do_flush()
        s.record()
        for _ in range(n_inner):
            fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) / n_inner)
    vals.sort()
    return vals[len(vals) // 2], vals[0]


def _graph_ms(fn, n_inner=10, rounds=20):
    """CUDA graph 回放：设备侧纯执行时间。

    捕获 n_inner 次调用 → 每次回放的设备时间是 n_inner 份，
    除以 n_inner 得到单次 kernel 的设备执行时间。**不含** Python 与派发。
    """
    # 捕获前必须先热身 + 用独立 stream（capture 不能有未完成的 host 同步）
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
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) / n_inner)
    vals.sort()
    return vals[len(vals) // 2], vals[0]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__}, "tiers": {}, "floor": {}}

    # ---- 空 kernel 的 graph 口径（纯设备 launch 代价）
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    tiny2 = torch.zeros(1, device="cuda", dtype=torch.float32)
    g_empty_med, g_empty_min = _graph_ms(lambda: tiny.fill_(0.0))
    g_empty2_med, _ = _graph_ms(lambda: (tiny.fill_(0.0), tiny2.fill_(0.0)))
    out["floor"] = {
        "graph_empty_1_median_ms": g_empty_med,
        "graph_empty_1_min_ms": g_empty_min,
        "graph_empty_2_median_ms": g_empty2_med,
        "graph_incremental_per_kernel_ms": g_empty2_med - g_empty_med,
    }
    print("graph empty 1x = %.6f ms  2x = %.6f ms  ⇒ 每个 kernel 增量 %.6f ms"
          % (g_empty_med, g_empty2_med, g_empty2_med - g_empty_med), flush=True)

    for uuid, M in TIERS:
        print("\n=== %s  M=%d E=%d k=%d ===" % (uuid, M, E, K), flush=True)
        x = G.make_inputs(M, E=E, seed=0)
        row = {"M": M}
        for name in ("aiter-topk-softmax", "torch-split"):
            fn = G.get(name)
            call = lambda fn=fn: fn(x, k=K)          # noqa: E731

            a = EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
            b2b_med, b2b_min = _b2b_ms(call)
            gm, gmin = _graph_ms(call)
            row[name] = {
                "event_isolated_median_ms": a["median_ms"],
                "event_isolated_min_ms": a["min_ms"],
                "b2b_amortized_median_ms": b2b_med,
                "b2b_amortized_min_ms": b2b_min,
                "cudagraph_device_median_ms": gm,
                "cudagraph_device_min_ms": gmin,
                "launch_overhead_ms": a["median_ms"] - gm,
                "launch_floor_ratio": (a["median_ms"] / (g_empty2_med - g_empty_med)
                                       if g_empty2_med > g_empty_med else None),
            }
            print("  %-22s iso=%.6f  b2b=%.6f  graph=%.6f  ⇒ host 侧 %.6f ms"
                  % (name, a["median_ms"], b2b_med, gm, a["median_ms"] - gm),
                  flush=True)
        out["tiers"][uuid] = row

    (ROOT / "results" / "floor_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/floor_analysis.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())