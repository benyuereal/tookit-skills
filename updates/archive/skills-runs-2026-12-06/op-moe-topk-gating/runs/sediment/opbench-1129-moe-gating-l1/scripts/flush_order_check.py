#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上面的 flush 敏感性是否真是「flush 大小」的效应，还是时间漂移？

flush_sensitivity.py 里 0→8→32→64 MB 的测值单调下降（40→44→29→16 µs）。
两种解释：
  H1 flush 越大给的主机提前量越多 ⇒ iso 越小（真实因果）
  H2 进程运行越久越快（频率爬升 / JIT 缓存变热）⇒ 顺序效应

判别：**随机顺序、多轮**。把每个 config 重复测 R 轮，每轮顺序打乱，
看同一个 config 的轮间极差 vs 跨 config 的差。
  - 若同 config 跨轮就波动到 16~40 µs ⇒ H2（顺序/漂移），
    那「flush 大小决定测值」的结论不能成立，报告里必须写清。
  - 若同 config 稳定、跨 config 有差 ⇒ H1。

复跑：python3 -I scripts/flush_order_check.py
"""
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402

FLUSH_MB = (0, 8, 32, 64)
ROUNDS = 5
WARMUP, ITERS = 10, 40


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
    return (vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])), vals[0]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}
    bufs = {mb: (torch.empty(mb * 1024 * 1024, dtype=torch.int8, device="cuda")
                 if mb else None) for mb in FLUSH_MB}
    rng = random.Random(0)

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fn = lambda: G.gating_topk_softmax(x, k=8)        # noqa: E731
        print("\n=== M=%d  随机顺序 %d 轮 ===" % (M, ROUNDS), flush=True)
        acc = {mb: [] for mb in FLUSH_MB}
        for r in range(ROUNDS):
            order = list(FLUSH_MB)
            rng.shuffle(order)
            line = []
            for mb in order:
                med, _ = measure(fn, bufs[mb])
                acc[mb].append(med)
                line.append("%dMB=%.5f" % (mb, med))
            print("  round %d: %s" % (r, "  ".join(line)), flush=True)

        tier = {}
        for mb in FLUSH_MB:
            v = sorted(acc[mb])
            tier["flush_%dMB" % mb] = {
                "rounds": acc[mb], "median": v[len(v) // 2],
                "min": v[0], "max": v[-1]}
            print("  flush=%-3d MB: median=%.5f  min=%.5f  max=%.5f  轮间极差=%.0f%%"
                  % (mb, v[len(v) // 2], v[0], v[-1],
                     (v[-1] / v[0] - 1) * 100), flush=True)
        meds = [tier["flush_%dMB" % mb]["median"] for mb in FLUSH_MB]
        tier["cross_config_spread_pct"] = (max(meds) / min(meds) - 1) * 100
        worst_within = max((tier["flush_%dMB" % mb]["max"] /
                            tier["flush_%dMB" % mb]["min"] - 1) * 100 for mb in FLUSH_MB)
        tier["worst_within_config_spread_pct"] = worst_within
        print("  ⇒ 跨 config 极差 %.0f%%；同 config 轮间最差 %.0f%%  ⇒ %s"
              % (tier["cross_config_spread_pct"], worst_within,
                 "顺序/漂移主导（H2）" if worst_within > 20 else
                 "flush 大小有真实效应（H1）"), flush=True)
        out["tiers"]["M%d" % M] = tier
        del x

    (ROOT / "results" / "flush_order_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/flush_order_check.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())