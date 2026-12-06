#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付入口的固定开销：把 gating_impl.gating_topk_softmax 逐步剥到裸露的 op 调用。

题面点名要查这一项：「入口函数里不要放会重复执行的慢操作，CPU 侧超过 GPU 20% 会单列」。
这里把每一层剥下来量，确认交付入口还剩多少税。

层次（从外到内）：
  L0  lambda: fn(x, k=8)                       —— 评测方最可能的调用形式（带 kwarg）
  L1  gating_topk_softmax(x, k=8)              —— 交付入口本体
  L2  gating_topk_softmax(x)                   —— 走默认 k
  L3  手写内联：dict 查找 + op(...)             —— 入口里各步骤的成本
  L4  op(w, idx, tei, x, False)                —— 裸 op
  L5  f_bound = torch.ops.aiter.topk_softmax 已绑定
  L6  torch tiny kernel                        —— 这台机器"发射一次"的下限

复跑：python3 -I scripts/entry_overhead.py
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


def host_us(fn, n=2000):
    for _ in range(300):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0)}, "rows": {}}
    M, K = 128, 8
    x = G.make_inputs(M, E=64, seed=0)
    w = torch.empty(M, K, dtype=torch.float32, device="cuda")
    idx = torch.empty(M, K, dtype=torch.int32, device="cuda")
    tei = torch.empty(M, K, dtype=torch.int32, device="cuda")
    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    G._op()                                   # 预热缓存 + 触发 torch.ops 注册
    op = torch.ops.aiter.topk_softmax

    probes = {
        "L6_torch_tiny": lambda: tiny.fill_(0.0),
        "L5_bound_op": lambda: op(w, idx, tei, x, False),
        "L0_lambda_kwarg": lambda: G.gating_topk_softmax(x, k=8),
        "L1_entry_kwarg": lambda: G.gating_topk_softmax(x, k=8),
        "L2_entry_default": lambda: G.gating_topk_softmax(x),
        "L3_inline_manual": lambda: op(G._CACHE[(M, 8, str(x.device))][0],
                                       G._CACHE[(M, 8, str(x.device))][1],
                                       G._CACHE[(M, 8, str(x.device))][2],
                                       x, False),
    }
    print("%-22s %10s" % ("path", "us/call"), flush=True)
    for name, fn in probes.items():
        us = host_us(fn)
        out["rows"][name] = us
        print("%-22s %10.3f" % (name, us), flush=True)

    l0 = out["rows"]["L0_lambda_kwarg"]
    l5 = out["rows"]["L5_bound_op"]
    l6 = out["rows"]["L6_torch_tiny"]
    out["entry_overhead_us"] = l0 - l5
    out["entry_overhead_vs_tiny_us"] = l0 - l6
    out["ratio_over_bare_us"] = l0 / l5 if l5 else None
    print("\n交付入口 − 裸 op            = %.3f µs" % (l0 - l5), flush=True)
    print("交付入口 / 裸 op            = %.2f×" % (l0 / l5), flush=True)
    print("交付入口 − torch tiny       = %.3f µs" % (l0 - l6), flush=True)

    (ROOT / "results" / "entry_overhead.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/entry_overhead.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())