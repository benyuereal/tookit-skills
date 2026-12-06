#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""per-call 的 host 侧代价：三条路径各要花多少 CPU 时间才能"发射出去"。

用 CPU 计时（perf_counter）围住**不 synchronize** 的连续调用：量的就是
Python/派发层把 kernel 塞进队列的成本。这不是 GPU 时间，是"每次调用都得付"
的固定税 —— 对 µs 级算子，它和 kernel 时间同量级甚至更大。

对比：
  torch tiny kernel     : torch 原生 op 的派发底线
  aiter.topk_softmax    : 被选中实现（自定义 op，经 torch.library）
  torch.softmax+topk    : 两个原生 op
  triton gating         : Triton launch 路径

复跑：python3 -I scripts/dispatch_cost.py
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


def host_us(fn, n=500):
    for _ in range(100):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__}, "rows": []}
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    x = G.make_inputs(128, E=64, seed=0)

    probes = {"torch_tiny_kernel": lambda: tiny.fill_(0.0)}
    import aiter

    M = x.shape[0]
    w = torch.empty(M, 8, dtype=torch.float32, device="cuda")
    i = torch.empty(M, 8, dtype=torch.int32, device="cuda")
    t = torch.empty(M, 8, dtype=torch.int32, device="cuda")
    op = torch.ops.aiter.topk_softmax
    probes["aiter_via_gating_impl"] = lambda: G.gating_topk_softmax(x, k=8)
    probes["aiter_direct_public"] = lambda: aiter.topk_softmax(w, i, t, x, False)
    probes["aiter_via_dispatcher"] = lambda: op(w, i, t, x, False)
    probes["torch_split"] = lambda: G.gating_torch_split(x, k=8)
    probes["torch_softmax_only"] = lambda: torch.softmax(x, dim=-1)

    try:
        from triton_gating import gating_triton
        probes["triton_gating"] = lambda: gating_triton(x, k=8)
    except Exception as ex:                                # noqa: BLE001
        print("triton 不可用: %s" % ex, flush=True)

    print("%-26s %12s" % ("path", "host_us/call"), flush=True)
    base = None
    for name, fn in probes.items():
        if fn is None:
            continue
        us = host_us(fn)
        if base is None:
            base = us
        out["rows"].append({"path": name, "host_us_per_call": us,
                            "over_torch_tiny_us": us - base})
        print("%-26s %12.3f   (+%.1f vs torch tiny)"
              % (name, us, us - base), flush=True)

    (ROOT / "results" / "dispatch_cost.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/dispatch_cost.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())