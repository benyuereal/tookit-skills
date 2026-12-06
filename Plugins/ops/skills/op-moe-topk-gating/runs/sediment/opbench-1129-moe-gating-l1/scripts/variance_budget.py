#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测量噪声预算：同进程、交替 A/B、多轮，看「同一实现两次测能差多少」。

为什么必须先做这一步：
  本机跨进程/跨时间的测值波动很大（同一 aiter 实现在不同次 bench_gating.py 里
  出现过 21.5 / 25.4 / 29.4 µs）。不先把噪声底量出来，任何「X 比 Y 快 Z%」
  都可能只是漂移。评审复测是**同进程交替**，所以这里就用那个口径。

方法（照评审的复测方式设计）：
  对每个变体，交替测 R 轮，每轮 N 次 event_isolated；
  报告：轮内 IQR、轮间极差、以及「交替同轮差」的分布。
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

ROUNDS = 8
ITERS = 50
WARMUP = 10


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "tiers": {}}
    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        fns = {n: (lambda f=G.get(n): f(x, k=8)) for n in
               ("aiter-topk-softmax", "torch-split")}
        print("\n=== M=%d 交替 %d 轮 × %d 次 ===" % (M, ROUNDS, ITERS), flush=True)
        acc = {n: [] for n in fns}
        pairs = []
        for r in range(ROUNDS):
            row = {}
            for n, call in fns.items():
                st = EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
                acc[n].append(st["median_ms"])
                row[n] = st["median_ms"]
            pairs.append(row)
            print("  round %d: %s" % (r, "  ".join(
                "%s=%.5f" % (k, v) for k, v in row.items())), flush=True)

        tier = {}
        for n, vals in acc.items():
            s = sorted(vals)
            tier[n] = {
                "round_medians": vals,
                "min": s[0], "max": s[-1], "median": statistics.median(s),
                "spread_max_over_min": s[-1] / s[0] if s[0] else None,
                "stdev": statistics.pstdev(s),
            }
            print("  %-22s median=%.5f  min=%.5f  max=%.5f  极差=%.1f%%  stdev=%.5f"
                  % (n, tier[n]["median"], s[0], s[-1],
                     (s[-1] / s[0] - 1) * 100, tier[n]["stdev"]), flush=True)

        # 交替同轮比：同一轮里 aiter/torch-split 的比值（评审复测关心的量）
        ratios = [p["aiter-topk-softmax"] / p["torch-split"] for p in pairs]
        tier["paired_ratio_aiter_over_torch"] = {
            "values": ratios, "median": statistics.median(ratios),
            "min": min(ratios), "max": max(ratios),
        }
        print("  同轮比值 aiter/torch-split: median=%.3f  范围 [%.3f, %.3f]"
              % (statistics.median(ratios), min(ratios), max(ratios)), flush=True)
        out["tiers"]["M%d" % M] = tier
        del x

    (ROOT / "results" / "variance_budget.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/variance_budget.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())