#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""参照算子：同机、同口径（CUDA graph，纯设备时间）下「一个 kernel 值多少」。

为什么需要它：
  知道 aiter 融合实现耗 13 µs 并不说明它慢——得知道**在这台机器上，
  一个能干这件事的 kernel 最少要多少**。这里量四类参照：

  1. empty       : 只写 1 个元素的 kernel                （launch 的纯设备代价）
  2. copy_40KB   : 拷一份 40 KB（M=128 的 gating_output）  （纯带宽，理论上限）
  3. softmax     : torch.softmax(M,64) 单 kernel          （只做前半段）
  4. topk        : torch.topk(probs,8) 单 kernel          （只做后半段）
  5. sum         : torch.sum(M,64,-1) 单 kernel 归约      （最省的"读一遍"）

对每个 M 都测，看固定代价与随 M 的斜率。

复跑：python3 -I scripts/op_baselines.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402
from timing import EventTimer                # noqa: E402

MS = [128, 8192]
E, K = 64, 8


def graph_ms(fn, n_inner=10, rounds=25):
    """CUDA graph 回放：纯设备执行时间（无 Python / 派发）。"""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(n_inner):
            fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    vals = []
    for _ in range(rounds):
        s.record(); g.replay(); e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) / n_inner)
    vals.sort()
    return vals[len(vals) // 2]


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__}, "rows": []}

    tiny = torch.zeros(1, device="cuda", dtype=torch.float32)
    e_empty = graph_ms(lambda: tiny.fill_(0.0))
    print("empty kernel graph = %.6f ms" % e_empty, flush=True)

    for M in MS:
        x = G.make_inputs(M, E=E, seed=0)
        p = torch.softmax(x, dim=-1)
        w, i = torch.topk(p, K, dim=-1, largest=True, sorted=True)
        dst = torch.empty_like(x)

        probes = {
            "empty": (lambda: tiny.fill_(0.0), 0),
            "copy_Mx64_fp32": (lambda: dst.copy_(x), M * E * 4 * 2),
            "sum_dim-1": (lambda: torch.sum(x, dim=-1), M * E * 4),
            "softmax": (lambda: torch.softmax(x, dim=-1), M * E * 4 * 2),
            "topk_k8": (lambda: torch.topk(p, K, dim=-1, largest=True, sorted=True),
                        M * E * 4 + M * K * 8),
            "aiter_fused": (lambda: G.gating_topk_softmax(x, k=K),
                            M * E * 4 + M * K * 8),
            "triton_fused": (None, M * E * 4 + M * K * 8),
        }
        try:
            from triton_gating import gating_triton
            probes["triton_fused"] = (lambda: gating_triton(x, k=K),
                                      M * E * 4 + M * K * 8)
        except Exception as ex:                            # noqa: BLE001
            print("  triton 不可用: %s" % ex, flush=True)

        print("\n=== M=%d E=%d k=%d ===" % (M, E, K), flush=True)
        print("  %-16s %12s %10s %10s" % ("op", "graph_ms", "bytes", "GB/s"),
              flush=True)
        row = {"M": M, "ops": {}}
        for name, (fn, nb) in probes.items():
            if fn is None:
                continue
            try:
                gr = graph_ms(fn)
            except Exception as ex:                        # noqa: BLE001
                print("  %-16s FAIL %s: %s" % (name, type(ex).__name__,
                                               str(ex)[:80]), flush=True)
                continue
            gbs = (nb / (gr * 1e-3) / 1e9) if gr > 0 else float("nan")
            iso = EventTimer().measure(fn, warmup=10, iters=30)
            row["ops"][name] = {"graph_ms": gr, "iso_median_ms": iso["median_ms"],
                                "bytes": nb, "effective_gbs": gbs,
                                "over_empty_ms": gr - e_empty}
            print("  %-16s %12.6f %10d %10.1f   (iso %.6f, 高出空 kernel %.6f)"
                  % (name, gr, nb, gbs, iso["median_ms"], gr - e_empty), flush=True)
        out["rows"].append(row)
        del x, p, w, i, dst

    out["empty_graph_ms"] = e_empty
    (ROOT / "results" / "op_baselines.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/op_baselines.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())