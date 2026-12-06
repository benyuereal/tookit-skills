#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决定性归因：event_isolated 的 29 µs 里，有多少是「GPU 在等 CPU 发射」。

原理：event 对测的是 **GPU 时间轴**上两个时间戳之差。如果 kernel 还没被
提交进队列，GPU 在 start 事件之后就空转 —— 这段空转会被算进 elapsed_time。
所以「iso 比 graph 大」可能是 (a) 真实设备时间更长，也可能是 (b) 主机没跟上。

判别实验：在 start 事件之前插入一段**已知时长**的 GPU 填充 kernel。
  - 若 iso 显著下降 ⇒ 之前是在等主机（(b)），填充把主机时间藏住了
  - 若 iso 不变     ⇒ 主机本来就是跟得上的，差额是真实设备时间（(a)）

填充必须**不碰被测算子的数据**（否则改变 L2 命中）。用一块独立的 32MB buffer。

复跑：python3 -I scripts/attribution.py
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

ITERS, WARMUP = 50, 10


def measure_iso(fn, filler=None, filler_ms=0.0, flush=None, iters=ITERS):
    """一次调用一对 event；filler 在 start 之前入队（制造 GPU 侧延迟）。"""
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(WARMUP):
        if flush is not None:
            flush.zero_()
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        if flush is not None:
            flush.zero_()
        if filler is not None:
            filler()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    vals.sort()
    return vals[len(vals) // 2], vals[0]


def host_wall(fn, flush=None, filler=None, iters=200):
    """同一序列的**主机墙钟**：用来对照 event 口径。"""
    for _ in range(20):
        if flush is not None:
            flush.zero_()
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        if flush is not None:
            flush.zero_()
        if filler is not None:
            filler()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000.0


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda")
    filler_buf = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda")

    # 先量 filler 自身时长
    f_ms, _ = measure_iso(lambda: None, filler=lambda: filler_buf.zero_())
    print("filler 自身时长 = %.5f ms（对 event 对口径）" % f_ms, flush=True)

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fn = lambda: G.gating_topk_softmax(x, k=8)        # noqa: E731
        print("\n=== M=%d ===" % M, flush=True)
        row = {}
        for label, kw in (
            ("A_iso_flush32MB", dict(flush=flush)),
            ("B_iso_flush32MB_plus_filler", dict(flush=flush,
                                                 filler=lambda: filler_buf.zero_())),
            ("C_iso_no_flush", dict()),
            ("D_iso_filler_only", dict(filler=lambda: filler_buf.zero_())),
        ):
            med, mn = measure_iso(fn, **kw)
            hw = host_wall(fn, **{k: v for k, v in kw.items()})
            row[label] = {"iso_median_ms": med, "iso_min_ms": mn,
                          "host_wall_ms": hw}
            print("  %-30s iso=%.5f  min=%.5f  host_wall=%.5f"
                  % (label, med, mn, hw), flush=True)

        gap = row["A_iso_flush32MB"]["iso_median_ms"] - \
            row["B_iso_flush32MB_plus_filler"]["iso_median_ms"]
        row["gap_A_minus_B_ms"] = gap
        print("  ⇒ A − B = %.5f ms   %s"
              % (gap, "（>0 ⇒ A 里有主机等待）" if gap > 0.001 else
                 "（≈0 ⇒ 主机本来就追得上，差额是真实设备时间）"), flush=True)
        out["tiers"]["M%d" % M] = row
        del x

    (ROOT / "results" / "attribution.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/attribution.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())