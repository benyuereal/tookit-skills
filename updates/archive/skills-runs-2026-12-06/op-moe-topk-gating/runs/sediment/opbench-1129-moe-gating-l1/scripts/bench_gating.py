#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主基准：M×64 top-k softmax（k=8）的耗时 + launch 地板分析。

产出：
  results/bench_std.json      评分唯一读取的性能文件
  results/bench_full.json     全部档位 × 全部变体 + launch 地板 + CPU 侧耗时
  results/bench_raw.log       逐轮 event 样本

口径：GPU event（torch.cuda.Event）、event_isolated、每轮前 flush 32MB L2、
前 warmup 轮丢弃、median 与 min 都记录。

复跑：
  python3 -I scripts/bench_gating.py
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G          # noqa: E402
from timing import EventTimer, time_launch_floor  # noqa: E402

# 评分基准的两个档位（axes 必须逐项一字不差）
TIERS = [
    ("pub-decode-128", {"E": 64, "TOPK": 8, "M": 128}),
    ("pub-prefill-8192", {"E": 64, "TOPK": 8, "M": 8192}),
]
# 补充档位：只为看 M 的缩放曲线（题面要求"至少两个 M 档位"，这两个用于地板归因）
EXTRA = [64, 256, 1024, 2048]

PEAK_ID = "peak_achievable:read"
PEAK_GBS = 1870.0

WARMUP = 10
ITERS = 50
REPEATS = 3          # 每个变体测 3 轮，取轮中位数 —— 单轮会被一次调度抖动带走

VARIANTS = ["aiter-topk-softmax", "torch-split"]


def _env():
    return {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "device": torch.cuda.get_device_name(0),
        "gcnArchName": torch.cuda.get_device_properties(0).gcnArchName,
        "python": platform.python_version(),
        "l2_cache_MB": torch.cuda.get_device_properties(0).L2_cache_size / 2**20,
        "gpu_total_GiB": round(
            torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
    }


def _cpu_side_ms(fn, arg, n=200):
    """量 Python 侧入口耗时（time.perf_counter 围住调用，不 synchronize）。

    为什么单独量：题面点名交付入口如果有固定开销（每次重新 CDLL 之类），
    报的 GPU 时间就代表不了 kernel 水平。这里只量"发起调用的 CPU 时间"。
    """
    for _ in range(20):
        fn(arg)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn(arg)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1000.0


def _run_variant(name, x):
    """测 REPEATS 轮，每轮各自的 median/min；对外报轮间中位数。

    为什么不是单轮 50 次：本机实测同一实现两次调用之间会有 µs 级漂移
    （p90 比 median 高 40%+），单轮取中位仍会被"整轮都偏慢"带走。
    """
    fn = G.get(name)
    call = lambda: fn(x, k=8)                            # noqa: E731
    rounds = [EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
              for _ in range(REPEATS)]
    meds = sorted(r["median_ms"] for r in rounds)
    mins = sorted(r["min_ms"] for r in rounds)
    n = len(meds)
    med = meds[n // 2] if n % 2 else 0.5 * (meds[n // 2 - 1] + meds[n // 2])
    out = {
        "median_ms": med,
        "min_ms": mins[0],
        "median_of_round_medians": meds,
        "min_of_round_mins": mins,
        "rounds": [{kk: r[kk] for kk in ("median_ms", "min_ms", "mean_ms", "p90_ms")}
                   for r in rounds],
        "iters": ITERS,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "l2_flush_bytes": rounds[0]["l2_flush_bytes"],
    }
    return out


def main():
    print("env:", json.dumps(_env(), ensure_ascii=False), flush=True)
    rows = []
    full = {"env": _env(), "tiers": [], "launch_floor": {}, "cpu_side": {}}

    # ---- launch 地板：先量，后面的所有归因都以它为尺
    print("\n== launch floor (empty kernel) ==", flush=True)
    floor1, floor2 = time_launch_floor(warmup=WARMUP, iters=ITERS)
    per_launch = floor2["median_ms"] - floor1["median_ms"]
    full["launch_floor"] = {
        "one_empty_kernel": {kk: floor1[kk] for kk in
                             ("median_ms", "min_ms", "mean_ms", "p90_ms")},
        "two_empty_kernels": {kk: floor2[kk] for kk in
                              ("median_ms", "min_ms", "mean_ms", "p90_ms")},
        "incremental_per_launch_ms": per_launch,
        "note": "单发射 = 1 个只写 1 元素的 torch kernel（fill_）；"
                "增量 = 两次 − 一次，消掉 event 记录本身的固定开销",
    }
    print("  empty kernel median = %.6f ms  min = %.6f ms"
          % (floor1["median_ms"], floor1["min_ms"]), flush=True)
    print("  2× empty  median = %.6f ms   ⇒ 增量/launch = %.6f ms"
          % (floor2["median_ms"], per_launch), flush=True)

    # ---- 主档位 + 补充档位
    all_ms = [t[1]["M"] for t in TIERS] + EXTRA
    for M in sorted(set(all_ms)):
        E = 64
        x = G.make_inputs(M, E=E, seed=0)
        tag = next((u for u, ax in TIERS if ax["M"] == M), "extra-M%d" % M)
        print("\n== M=%d E=%d k=8 (%s) ==" % (M, E, tag), flush=True)
        tier = {"uuid": tag, "M": M, "E": E, "TOPK": 8, "variants": {}}
        for name in VARIANTS:
            st = _run_variant(name, x)
            tier["variants"][name] = st
            print("  %-22s median=%.6f  min=%.6f   （%d 轮中位: %s）"
                  % (name, st["median_ms"], st["min_ms"], REPEATS,
                     ["%.5f" % m for m in st["median_of_round_medians"]]),
                  flush=True)

        # CPU 侧入口耗时（每变体）
        for name in VARIANTS:
            fn = G.get(name)
            full["cpu_side"]["M%d/%s" % (M, name)] = _cpu_side_ms(
                lambda a: fn(a, k=8), x)
        print("  cpu-side (aiter) = %.4f ms   (torch-split) = %.4f ms"
              % (full["cpu_side"]["M%d/aiter-topk-softmax" % M],
                 full["cpu_side"]["M%d/torch-split" % M]), flush=True)

        full["tiers"].append(tier)

        # —— 只有评分档位进 bench_std
        for uuid, axes in TIERS:
            if axes["M"] != M:
                continue
            st = tier["variants"]["aiter-topk-softmax"]
            rows.append({
                "uuid": uuid,
                "axes": {"E": axes["E"], "TOPK": axes["TOPK"], "M": axes["M"]},
                "median_ms": st["median_ms"],
                "min_ms": st["min_ms"],
                "iters": st["iters"],
                "warmup": st["warmup"],
                "l2_flush_bytes": st["l2_flush_bytes"],
            })

    # ---- 落盘
    (ROOT / "results").mkdir(exist_ok=True)
    bench_std = {
        "task": "moe-gating-topk-softmax",
        "shapes": rows,
        "denominator": {"peak_id": PEAK_ID, "value_gbs": PEAK_GBS},
        "impl": ("scripts/gating_impl.py:gating_topk_softmax  —  "
                 "aiter.topk_softmax(need_renorm=False) 单 kernel 融合，"
                 "softmax 后取 top-8 原始概率（不归一化）"),
    }
    (ROOT / "results" / "bench_std.json").write_text(
        json.dumps(bench_std, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "results" / "bench_full.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== 落盘 ==", flush=True)
    print("  results/bench_std.json", flush=True)
    print("  results/bench_full.json", flush=True)
    for r in rows:
        print("  %-18s M=%-5d median=%.6f ms  min=%.6f ms  (%.2f× launch)"
              % (r["uuid"], r["axes"]["M"], r["median_ms"], r["min_ms"],
                 r["median_ms"] / per_launch if per_launch else float("nan")),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())