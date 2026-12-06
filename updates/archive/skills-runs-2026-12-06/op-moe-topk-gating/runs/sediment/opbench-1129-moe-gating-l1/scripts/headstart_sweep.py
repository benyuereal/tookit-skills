#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扫描「主机提前量」：给 GPU 越来越长的排队工作，看 iso 收敛到哪。

模型：
    iso_measured = max(device_time, host_lead_needed)   （粗略）
  给出足够的主机提前量后，iso 收敛到 device_time。

做法：在 start 事件**之前**入队 N 个独立填充 kernel（互不相关、不碰被测算子数据），
填充总时长从 0 增到 ~100 µs，记录 iso。

**关键**：填充必须在 start 之前，这样它只消耗 GPU 时间、不进入 event 区间。

复跑：python3 -I scripts/headstart_sweep.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402

WARMUP, ITERS = 10, 40
NS = (0, 1, 2, 4, 8, 16)


def measure(fn, n_fill, fill_buf, flush, iters=ITERS):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(WARMUP):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        flush.zero_()
        for _ in range(n_fill):
            fill_buf.zero_()               # 只占 GPU 时间，与 fn 无关
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    vals.sort()
    return vals[len(vals) // 2], vals[0]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda")
    fill = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda")

    # 单个填充 kernel 的时长
    one = measure(lambda: None, 1, fill, flush)
    print("单个填充 kernel ≈ %.5f ms" % one[0], flush=True)
    out["one_fill_ms"] = one[0]

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fn = lambda: G.gating_topk_softmax(x, k=8)        # noqa: E731
        print("\n=== M=%d ===" % M, flush=True)
        rows = []
        for n in NS:
            med, mn = measure(fn, n, fill, flush)
            rows.append({"n_fill": n, "fill_ms": n * one[0],
                         "iso_median_ms": med, "iso_min_ms": mn})
            print("  n_fill=%-2d (提前量 %6.3f ms)  iso=%.5f  min=%.5f"
                  % (n, n * one[0], med, mn), flush=True)
        base = rows[0]["iso_median_ms"]
        conv = rows[-1]["iso_median_ms"]
        out["tiers"]["M%d" % M] = {
            "rows": rows,
            "iso_at_zero_fill_ms": base,
            "iso_converged_ms": conv,
            "host_wait_ms": base - conv,
            "host_wait_pct": (base - conv) / base * 100,
        }
        print("  ⇒ 0 提前量 %.5f → 收敛 %.5f ms，其中主机等待 %.5f ms (%.0f%%)"
              % (base, conv, base - conv, (base - conv) / base * 100), flush=True)
        del x

    (ROOT / "results" / "headstart_sweep.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/headstart_sweep.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())