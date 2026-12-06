#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M 扫描：分离「固定代价」与「随 M 增长的部分」。

每种量法各测 7 个 M：
  iso   = event_isolated（报告主口径，含 host 派发）
  graph = CUDA graph 回放（纯设备执行，无 Python）
两者之差 ≈ host 侧派发时间。

**固定代价**由 graph 曲线的小 M 截距给出；**每行成本**由大 M 斜率给出。
再与「纯带宽耗时」= bytes / 1870 GB/s 比，看带宽是不是约束。

复跑：python3 -I scripts/sweep_M.py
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

E, K = 64, 8
MS = [1, 8, 32, 128, 512, 2048, 8192]
PEAK_GBS = 1870.0


def _graph_ms(fn, n_inner=10, rounds=20):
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


def bytes_of(M, E=64, k=8):
    """gating_output 读 + weights 写 + indices 写（不含 tei：那是实现的内部占位）。"""
    return M * E * 4 + M * k * 4 + M * k * 4


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__,
                   "L2_MB": torch.cuda.get_device_properties(0).L2_cache_size / 2**20},
           "peak_gbs": PEAK_GBS, "rows": []}

    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    empty_graph = _graph_ms(lambda: tiny.fill_(0.0))
    out["empty_kernel_graph_ms"] = empty_graph
    print("empty kernel (graph) = %.6f ms" % empty_graph, flush=True)
    print("%8s %12s %12s %12s %10s %10s" %
          ("M", "iso_med", "graph_med", "host≈", "bytes", "bw_us"), flush=True)

    for M in MS:
        x = G.make_inputs(M, E=E, seed=0)
        fn = G.gating_topk_softmax
        call = lambda: fn(x, k=K)                          # noqa: E731
        iso = EventTimer().measure(call, warmup=10, iters=50)
        gr = _graph_ms(call)
        nb = bytes_of(M)
        bw_us = nb / (PEAK_GBS * 1e9) * 1e6
        row = {"M": M, "iso_median_ms": iso["median_ms"],
               "iso_min_ms": iso["min_ms"], "graph_ms": gr,
               "host_side_ms": iso["median_ms"] - gr,
               "bytes": nb, "bandwidth_only_us": bw_us,
               "graph_over_empty": gr / empty_graph if empty_graph else None}
        out["rows"].append(row)
        print("%8d %12.6f %12.6f %12.6f %10d %10.3f"
              % (M, iso["median_ms"], gr, iso["median_ms"] - gr, nb, bw_us),
              flush=True)
        del x

    # 线性拟合大 M 段（2048..8192）求每行成本与截距
    tail = [r for r in out["rows"] if r["M"] >= 2048]
    if len(tail) >= 2:
        n = len(tail)
        sx = sum(r["M"] for r in tail)
        sy = sum(r["graph_ms"] for r in tail)
        sxx = sum(r["M"] ** 2 for r in tail)
        sxy = sum(r["M"] * r["graph_ms"] for r in tail)
        slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        icept = (sy - slope * sx) / n
        out["fit"] = {"slope_ms_per_row": slope, "intercept_ms": icept,
                      "fit_range_M": [tail[0]["M"], tail[-1]["M"]]}
        print("\n大 M 段线性拟合：graph_ms ≈ %.3e × M + %.6f ms"
              % (slope, icept), flush=True)
        print("  ⇒ 每行 %.3f ns，固定截距 %.3f µs"
              % (slope * 1e6, icept * 1e3), flush=True)
        print("  ⇒ 每行字节 %d B，等效带宽 %.1f GB/s"
              % (bytes_of(1), bytes_of(1) / (slope * 1e-3) / 1e9), flush=True)

    (ROOT / "results" / "sweep_M.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/sweep_M.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())