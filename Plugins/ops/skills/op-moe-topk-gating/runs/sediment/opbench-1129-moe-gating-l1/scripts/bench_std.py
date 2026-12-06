#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""终版基准：题面协议 + 同协议下的空 kernel 参照。

协议（与题面逐项一致，不可改）：
  - GPU event（torch.cuda.Event）计时，**不用 wall clock**
  - event_isolated：每次调用一对 event，调用后 synchronize
  - 每轮前 flush 32 MB L2（设备 L2 = 8 MB，4× 覆盖）
  - 前 10 轮 warmup 丢弃，计 50 轮，报 median 与 min
  - 每档测 3 遍取轮中位数

**关键补充**：同一个协议下再量一个「空 kernel」（只写 1 个 float）。
  t_op / t_empty 就是「这一段相当于几次最小 launch」——这是地板分析的分子分母，
  两者口径相同，相除才有意义。

产出：results/bench_std.json（评分唯一读取）、results/bench_final.json

复跑：python3 -I scripts/bench_std.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

TIERS = [
    ("pub-decode-128", {"E": 64, "TOPK": 8, "M": 128}),
    ("pub-prefill-8192", {"E": 64, "TOPK": 8, "M": 8192}),
]
PEAK_ID = "peak_achievable:read"
PEAK_GBS = 1870.0
WARMUP, ITERS, REPEATS = 10, 50, 3

IMPL = ("scripts/gating_impl.py:gating_topk_softmax  —  "
        "aiter.topk_softmax(need_renorm=False) 单 kernel 融合，"
        "softmax 后取 top-8 原始概率（不归一化）")


def _env():
    p = torch.cuda.get_device_properties(0)
    return {"torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "device": torch.cuda.get_device_name(0),
            "gcnArchName": p.gcnArchName,
            "L2_MB": p.L2_cache_size / 2**20,
            "python": platform.python_version()}


def _median_rounds(call, repeats=REPEATS):
    rounds = [EventTimer().measure(call, warmup=WARMUP, iters=ITERS)
              for _ in range(repeats)]
    meds = sorted(r["median_ms"] for r in rounds)
    mins = sorted(r["min_ms"] for r in rounds)
    n = len(meds)
    med = meds[n // 2] if n % 2 else 0.5 * (meds[n // 2 - 1] + meds[n // 2])
    return {"median_ms": med, "min_ms": mins[0],
            "round_medians": meds, "round_mins": mins,
            "iters": ITERS, "warmup": WARMUP, "repeats": repeats,
            "l2_flush_bytes": rounds[0]["l2_flush_bytes"],
            "p90_of_first_round_ms": rounds[0]["p90_ms"]}


def main():
    t_start = time.time()
    env = _env()
    print("env:", json.dumps(env, ensure_ascii=False), flush=True)

    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    tiny2 = torch.zeros(1, device="cuda", dtype=torch.float32)

    print("\n== 同协议参照：空 kernel（只写 1 个 float）==", flush=True)
    empty1 = _median_rounds(lambda: tiny.fill_(0.0))
    empty2 = _median_rounds(lambda: (tiny.fill_(0.0), tiny2.fill_(0.0)))
    print("  1× empty: median=%.6f  min=%.6f" % (empty1["median_ms"],
                                                 empty1["min_ms"]), flush=True)
    print("  2× empty: median=%.6f  min=%.6f" % (empty2["median_ms"],
                                                 empty2["min_ms"]), flush=True)

    rows, tiers = [], []
    for uuid, axes in TIERS:
        M = axes["M"]
        x = G.make_inputs(M, E=axes["E"], seed=0)
        fn = G.gating_topk_softmax
        st = _median_rounds(lambda: fn(x, k=axes["TOPK"]))
        tiers.append({"uuid": uuid, "axes": axes, **st})
        print("\n== %s  M=%d E=%d TOPK=%d ==" % (uuid, M, axes["E"], axes["TOPK"]),
              flush=True)
        print("  %s" % IMPL.split("  —  ")[0], flush=True)
        print("  median=%.6f ms  min=%.6f ms  （3 轮: %s）"
              % (st["median_ms"], st["min_ms"],
                 ["%.5f" % m for m in st["round_medians"]]), flush=True)
        print("  ⇒ 相对空 kernel：%.2f× (median)   %.2f× (min)"
              % (st["median_ms"] / empty1["median_ms"],
                 st["min_ms"] / empty1["min_ms"]), flush=True)
        rows.append({
            "uuid": uuid,
            "axes": {"E": axes["E"], "TOPK": axes["TOPK"], "M": axes["M"]},
            "median_ms": st["median_ms"],
            "min_ms": st["min_ms"],
            "iters": ITERS,
            "warmup": WARMUP,
            "l2_flush_bytes": st["l2_flush_bytes"],
        })
        del x

    doc = {
        "task": "moe-gating-topk-softmax",
        "shapes": rows,
        "denominator": {"peak_id": PEAK_ID, "value_gbs": PEAK_GBS},
        "impl": IMPL,
    }
    p = ROOT / "results" / "bench_std.json"
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    full = {
        "env": env,
        "impl": IMPL,
        "protocol": {
            "timer": "torch.cuda.Event (GPU event, 非 wall clock)",
            "measure_mode": "event_isolated",
            "l2_flush_bytes": 32 * 1024 * 1024,
            "warmup": WARMUP, "iters": ITERS, "repeats": REPEATS,
        },
        "reference_empty_kernel": {"one": empty1, "two": empty2,
                                   "incremental_per_launch_ms":
                                   empty2["median_ms"] - empty1["median_ms"]},
        "tiers": tiers,
        "elapsed_s": time.time() - t_start,
    }
    (ROOT / "results" / "bench_final.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n== 落盘 ==", flush=True)
    print("  results/bench_std.json  (评分读取)", flush=True)
    print("  results/bench_final.json", flush=True)
    print("  empty kernel 单次 launch 增量 = %.6f ms"
          % (empty2["median_ms"] - empty1["median_ms"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())