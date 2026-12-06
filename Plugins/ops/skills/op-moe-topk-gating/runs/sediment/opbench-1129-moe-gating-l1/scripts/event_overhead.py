#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""event 对自身的固定开销 —— 解释 event_isolated 与 CUDA graph 的差额。

为什么必须量：
  报告主口径是 event_isolated。它 = 设备执行 + 两个 event 的记录代价。
  不把这个常数扣掉，「X µs 里有多少是 kernel」会被高估，地板分析就错。

量法（每轮都先 flush 32MB，保证队列里已有活干、host 提交不成为瓶颈）：
  E0: start.record(); end.record()                 —— 纯 event 对
  E1: start.record(); <1 次极小 kernel>; end.record()
  E2: start.record(); <2 次极小 kernel>; end.record()
E1−E0 = 单次极小 kernel 的设备侧代价（含 launch）。

复跑：python3 -I scripts/event_overhead.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from timing import EventTimer                # noqa: E402


def main():
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    tiny2 = torch.zeros(1, device="cuda", dtype=torch.float32)
    t = EventTimer()

    def pair_only():
        return None

    def one():
        tiny.fill_(0.0)

    def two():
        tiny.fill_(0.0)
        tiny2.fill_(0.0)

    def three():
        tiny.fill_(0.0)
        tiny2.fill_(0.0)
        tiny.fill_(1.0)

    res = {}
    for name, fn in (("E0_event_pair_only", pair_only),
                     ("E1_one_tiny_kernel", one),
                     ("E2_two_tiny_kernels", two),
                     ("E3_three_tiny_kernels", three)):
        st = t.measure(fn, warmup=10, iters=60)
        res[name] = {"median_ms": st["median_ms"], "min_ms": st["min_ms"],
                     "p90_ms": st["p90_ms"]}
        print("%-22s median=%.6f  min=%.6f  p90=%.6f"
              % (name, st["median_ms"], st["min_ms"], st["p90_ms"]), flush=True)

    slope = (res["E3_three_tiny_kernels"]["median_ms"]
             - res["E1_one_tiny_kernel"]["median_ms"]) / 2.0
    event_pair = res["E0_event_pair_only"]["median_ms"]
    res["event_pair_overhead_ms"] = event_pair
    res["marginal_per_launch_ms"] = slope
    print("\nevent 对固定开销 = %.6f ms" % event_pair, flush=True)
    print("每个额外 launch 的边际代价 = %.6f ms" % slope, flush=True)
    print("⇒ event_isolated 口径下，一次调用的可解释下限 = event 对 + 1×launch"
          " = %.6f ms" % (event_pair + slope), flush=True)

    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__}, **res}
    (ROOT / "results" / "event_overhead.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/event_overhead.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())