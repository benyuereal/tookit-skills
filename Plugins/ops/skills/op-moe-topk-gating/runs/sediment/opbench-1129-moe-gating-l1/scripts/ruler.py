#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""地板尺子：把「空 kernel」和「被测算子」**交替**测，给出可辩护的比值。

为什么单独写这个：
  bench_std.py 里先测空 kernel、再测算子，两次之间隔着几十秒。
  空的 median 7.84 µs 但"两次空 kernel 减一次"却是 9.92 µs —— 自相矛盾，
  说明那是跨时间段漂移，不是 launch 代价。

  正确做法是**同一轮里交替**，让漂移对两边同等作用（评审复测也是这么做的）。

测三个东西，每轮交替：
  empty_1 : 1 次极小 kernel             (launch 地板)
  empty_2 : 2 次极小 kernel             (斜率 ⇒ 单次 launch 的边际代价)
  op      : 被测算子                     (地板分析的分子)

R 轮取中位，同时报"同轮比值"的分布 —— 那才是能对抗漂移的量。

复跑：python3 -I scripts/ruler.py
"""
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

ROUNDS = 7
WARMUP, ITERS = 10, 50


def main():
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    tiny2 = torch.zeros(1, device="cuda", dtype=torch.float32)
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "L2_MB": torch.cuda.get_device_properties(0).L2_cache_size / 2**20},
           "rounds": ROUNDS, "tiers": {}}

    probes_global = {
        "empty_1": lambda: tiny.fill_(0.0),
        "empty_2": lambda: (tiny.fill_(0.0), tiny2.fill_(0.0)),
    }

    per_tier = {}
    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        per_tier["M%d" % M] = lambda x=x: G.gating_topk_softmax(x, k=8)

    all_probes = dict(probes_global)
    all_probes.update({"op_M128": per_tier["M128"], "op_M8192": per_tier["M8192"]})

    acc = {k: [] for k in all_probes}
    print("%-3s " % "r" + "  ".join("%-12s" % k for k in all_probes), flush=True)
    for r in range(ROUNDS):
        line = {}
        for name, fn in all_probes.items():
            st = EventTimer().measure(fn, warmup=WARMUP, iters=ITERS)
            acc[name].append(st["median_ms"])
            line[name] = st["median_ms"]
        print("%-3d " % r + "  ".join("%-12.6f" % line[k] for k in all_probes),
              flush=True)

    stats = {}
    for name, vals in acc.items():
        s = sorted(vals)
        stats[name] = {"rounds": vals, "median": statistics.median(s),
                       "min": s[0], "max": s[-1],
                       "spread_pct": (s[-1] / s[0] - 1) * 100}
        print("%-12s median=%.6f  min=%.6f  max=%.6f  极差=%.0f%%"
              % (name, stats[name]["median"], s[0], s[-1],
                 stats[name]["spread_pct"]), flush=True)

    # 同轮比值（对抗漂移）
    for M in (128, 8192):
        rs = [row / acc["empty_1"][i] if False else acc["op_M%d" % M][i] / acc["empty_1"][i]
              for i in range(ROUNDS)]
        stats["ratio_op_M%d_over_empty1" % M] = {
            "values": rs, "median": statistics.median(rs),
            "min": min(rs), "max": max(rs)}
    # 每轮 launch 边际代价（empty_2 − empty_1）
    deltas = [acc["empty_2"][i] - acc["empty_1"][i] for i in range(ROUNDS)]
    stats["per_launch_increment"] = {
        "values": deltas, "median": statistics.median(deltas),
        "min": min(deltas), "max": max(deltas)}

    print("\n== 地板尺子 ==", flush=True)
    print("  单次极小 kernel（event_isolated 口径，含 event 对开销）= %.6f ms"
          % stats["empty_1"]["median"], flush=True)
    print("  每多一次 launch 的边际代价 = %.6f ms"
          % stats["per_launch_increment"]["median"], flush=True)
    for M in (128, 8192):
        k = "ratio_op_M%d_over_empty1" % M
        print("  op(M=%d) / empty_1 = %.2f×  （同轮比值范围 [%.2f, %.2f]）"
              % (M, stats[k]["median"], stats[k]["min"], stats[k]["max"]), flush=True)

    out["stats"] = stats
    (ROOT / "results" / "ruler.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/ruler.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())