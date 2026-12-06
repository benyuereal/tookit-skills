#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L2 flush 大小对测值的影响 —— 决定报告用哪个口径。

题面要求「每轮前 flush L2」。设备 L2 = 8 MB，所以 32 MB（4×）是安全选择。
但 flush 本身要花 ~40 µs GPU 时间，会不会反而把测值带偏？这里做敏感性扫描：

  flush = 0 / 8 / 32 / 64 MB
  对每个档位量 iso（一个 event 对）与 meter（flush 也算进去的整体）

判据：若各档 flush 下 iso 稳定 ⇒ 测值对该口径不敏感，报 32 MB 的数即可。
      若敏感 ⇒ 必须在报告里写明用了哪个，并解释为什么。

复跑：python3 -I scripts/flush_sensitivity.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402

WARMUP, ITERS = 15, 60
FLUSH_MB = (0, 8, 32, 64)


def measure(fn, flush_buf, iters=ITERS):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(WARMUP):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    vals.sort()
    n = len(vals)
    med = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return med, vals[0]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "L2_MB": torch.cuda.get_device_properties(0).L2_cache_size / 2**20},
           "tiers": {}}
    bufs = {mb: (torch.empty(mb * 1024 * 1024, dtype=torch.int8, device="cuda")
                 if mb else None) for mb in FLUSH_MB}

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fn = lambda: G.gating_topk_softmax(x, k=8)        # noqa: E731
        print("\n=== M=%d  (gating_output %.1f KB) ===" % (M, M * 64 * 4 / 1024),
              flush=True)
        rows = {}
        for mb in FLUSH_MB:
            med, mn = measure(fn, bufs[mb])
            rows["flush_%dMB" % mb] = {"iso_median_ms": med, "iso_min_ms": mn}
            print("  flush=%-3d MB   iso median=%.5f  min=%.5f" % (mb, med, mn),
                  flush=True)
        vals = [v["iso_median_ms"] for v in rows.values()]
        rows["spread_pct"] = (max(vals) / min(vals) - 1) * 100
        print("  ⇒ 跨 flush 档极差 %.1f%%" % rows["spread_pct"], flush=True)
        out["tiers"]["M%d" % M] = rows
        del x

    (ROOT / "results" / "flush_sensitivity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/flush_sensitivity.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())