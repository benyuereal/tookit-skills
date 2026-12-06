#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""launch 地板：一次调用的固定代价是多少 —— 用**两点差分**而不是单点。

为什么不用单点：
  `E0 只记 event 对` 与 `E1 一次极小 kernel` 各自都含 event 开销，
  且 event 记录本身在队列里要占一个包，代价不稳。差分 N 次同种 kernel
  才能把「每多一次 launch 要多花多少」稳定量出来。

量三组：
  A. tiny torch kernel × {1,2,4,8}          —— 不经过自定义 op 派发
  B. aiter.topk_softmax × {1,2,4,8}          —— 真实被测算子（M 固定）
  C. 斜率 / 截距线性拟合 ⇒ 每次调用的边际代价 & 固定截距

判据：若 B 的斜率 ≈ A 的斜率，则「第二次调用起」的代价就是纯 launch；
     若 B 的斜率 >> A，说明还有随调用的其它代价（如 out 参数校验、host 同步）。

复跑：python3 -I scripts/launch_floor.py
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

NS = (1, 2, 4, 8)
WARMUP, ITERS = 10, 40


def fit(xs, ys):
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    d = n * sxx - sx * sx
    slope = (n * sxy - sx * sy) / d
    icept = (sy - slope * sx) / n
    return slope, icept


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "groups": {}}
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)

    # A: tiny torch kernel
    xs, ys = [], []
    print("== A. tiny torch kernel (fill_ 1 element) ==", flush=True)
    for n in NS:
        def call(n=n):
            for _ in range(n):
                tiny.fill_(0.0)
        st = EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
        xs.append(n); ys.append(st["median_ms"])
        print("  n=%-2d median=%.6f  min=%.6f" % (n, st["median_ms"], st["min_ms"]),
              flush=True)
    a_slope, a_icept = fit(xs, ys)
    out["groups"]["tiny_torch_kernel"] = {
        "points": dict(zip(map(str, xs), ys)),
        "per_launch_ms": a_slope, "intercept_ms": a_icept}
    print("  ⇒ 每次 launch %.6f ms，截距 %.6f ms" % (a_slope, a_icept), flush=True)

    # B: aiter 真实算子，两个 M
    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fn = G.gating_topk_softmax
        xs, ys = [], []
        print("\n== B. aiter.topk_softmax  M=%d ==" % M, flush=True)
        for n in NS:
            def call(n=n, x=x):
                for _ in range(n):
                    fn(x, k=8)
            st = EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
            xs.append(n); ys.append(st["median_ms"])
            print("  n=%-2d median=%.6f  min=%.6f  (n=1 是 event_isolated 口径)"
                  % (n, st["median_ms"], st["min_ms"]), flush=True)
        b_slope, b_icept = fit(xs, ys)
        out["groups"]["aiter_M%d" % M] = {
            "points": dict(zip(map(str, xs), ys)),
            "per_call_ms": b_slope, "intercept_ms": b_icept}
        print("  ⇒ 每多一次调用 %.6f ms，截距 %.6f ms" % (b_slope, b_icept), flush=True)

        # C: torch-split 同口径（它是两个 kernel，斜率应约为 2× launch + 中间量）
        fn2 = G.gating_torch_split
        xs2, ys2 = [], []
        for n in NS:
            def call2(n=n, x=x):
                for _ in range(n):
                    fn2(x, k=8)
            st = EventTimer().measure(call2, warmup=WARMUP, iters=ITERS)
            xs2.append(n); ys2.append(st["median_ms"])
        c_slope, c_icept = fit(xs2, ys2)
        out["groups"]["torch_split_M%d" % M] = {
            "points": dict(zip(map(str, xs2), ys2)),
            "per_call_ms": c_slope, "intercept_ms": c_icept}
        print("  torch-split: 每次调用 %.6f ms，截距 %.6f ms"
              % (c_slope, c_icept), flush=True)
        del x

    out["summary"] = {
        "event_pair_and_1_launch_ms": a_icept + a_slope,
        "per_launch_ms": a_slope,
        "note": "event_isolated 口径下一次调用的下限 ≈ 截距 + 1×斜率",
    }
    (ROOT / "results" / "launch_floor.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n⇒ launch 地板（event_isolated 口径，一次调用）= %.6f ms"
          % (a_icept + a_slope), flush=True)
    print("✓ results/launch_floor.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())