#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""host 派发路径：aiter.topk_softmax 的 15 µs 主机时间花在哪一层？

对比三条**语义相同**的调用路径：
  P1  aiter.topk_softmax(...)             —— 公开 API（经 torch.library 自定义 op）
  P2  torch.ops.aiter.topk_softmax(...)   —— 直接走 dispatcher，跳过 Python 包装
  P3  预取 bound method + 预分配输出        —— 消掉每调用的属性查找

判据：若 P2/P3 明显低于 P1，说明"融合 kernel 已到顶"这个结论要改成
"还能靠减少派发层再拿一截"。若三者接近，说明 15 µs 是这台机器
自定义 op 派发的固有代价，换实现改不动。

复跑：python3 -I scripts/host_dispatch.py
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

E, K = 64, 8


def host_ms(fn, n=400):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1000.0


def main():
    import aiter
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__, "aiter": getattr(aiter, "__version__", "?")},
           "paths": {}}

    for M in (128, 8192):
        x = G.make_inputs(M, E=E, seed=0)
        w = torch.empty(M, K, dtype=torch.float32, device="cuda")
        idx = torch.empty(M, K, dtype=torch.int32, device="cuda")
        tei = torch.empty(M, K, dtype=torch.int32, device="cuda")
        print("\n=== M=%d ===" % M, flush=True)

        # P1: 公开 API（gating_impl 里的调用方式）
        p1 = host_ms(lambda: aiter.topk_softmax(w, idx, tei, x, False))

        # P2: 直接 dispatcher
        op = torch.ops.aiter.topk_softmax
        p2 = host_ms(lambda: op(w, idx, tei, x, False))

        # P3: bound method + 预分配（无属性查找、无 wrapper）
        f = op
        p3 = host_ms(lambda f=f, w=w, idx=idx, tei=tei, x=x: f(w, idx, tei, x, False))

        # P4: 空转参照 —— 同一个 kernel 但 M=1（隔离"派发"与"数据量"）
        x1 = x[:1].contiguous()
        w1 = w[:1].contiguous() if False else torch.empty(1, K, dtype=torch.float32, device="cuda")
        i1 = torch.empty(1, K, dtype=torch.int32, device="cuda")
        t1 = torch.empty(1, K, dtype=torch.int32, device="cuda")
        p4 = host_ms(lambda: aiter.topk_softmax(w1, i1, t1, x1, False))

        # P5: 纯 python 空函数（量 host_ms 自身的基线噪声）
        p5 = host_ms(lambda: None)

        # P6: 一个极小的 torch kernel（不经过自定义 op 派发）
        tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
        p6 = host_ms(lambda: tiny.fill_(0.0))

        row = {"M": M, "P1_public_api": p1, "P2_dispatcher": p2,
               "P3_bound_prealloc": p3, "P4_M1_public_api": p4,
               "P5_python_noop": p5, "P6_tiny_torch_kernel": p6}
        out["paths"]["M%d" % M] = row
        for k, v in row.items():
            print("  %-24s %.5f ms" % (k, v), flush=True)
        print("  ⇒ 公开 API 相对 dispatcher 多花 %.5f ms；相对极小 torch kernel 多花 %.5f ms"
              % (p1 - p2, p1 - p6), flush=True)

    (ROOT / "results" / "host_dispatch.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/host_dispatch.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())