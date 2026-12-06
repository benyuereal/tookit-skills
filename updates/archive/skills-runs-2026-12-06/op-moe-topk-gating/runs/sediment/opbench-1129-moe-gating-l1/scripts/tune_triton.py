#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 M=8192 上扫 Triton 配置，看 aiter 的设备侧 19 µs 还有多少空间。

aiter 在 M=8192 的设备时间 ≈ 19 µs，搬 2.6 MB ⇒ 137 GB/s，
而同机拷贝能到 626 GB/s。这中间到底是"top-k 的固有代价"还是"实现没吃满带宽"？
只有一个办法回答：写一个能上带宽的版本。

配置维度：
  rows_per_program : 一个 program 处理几行（1 / 2 / 4 / 8）
  num_warps        : 1 / 2 / 4

判据：若最好配置显著低于 19 µs ⇒ 还有空间，结论要改写；
      若都打不过 aiter ⇒ 19 µs 是这个形状的实际可达值。

复跑：python3 -I scripts/tune_triton.py
"""
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402

E, K = 64, 8


@triton.jit
def _k(g_ptr, w_ptr, i_ptr, M, R: tl.constexpr, E: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    mask_r = rows < M
    offs = tl.arange(0, E)
    x = tl.load(g_ptr + rows[:, None] * E + offs[None, :],
                mask=mask_r[:, None], other=float("-inf"))
    m = tl.max(x, 1)[:, None]
    e = tl.exp(x - m)
    s = tl.sum(e, 1)[:, None]
    p = e / s

    for i in tl.static_range(K):
        idx = tl.argmax(p, 1)
        val = tl.max(p, 1)
        tl.store(w_ptr + rows * K + i, val, mask=mask_r)
        tl.store(i_ptr + rows * K + i, idx.to(tl.int32), mask=mask_r)
        p = tl.where(offs[None, :] == idx[:, None], float("-inf"), p)


def run_cfg(x, R, warps):
    M = x.shape[0]
    w = torch.empty(M, K, dtype=torch.float32, device=x.device)
    idx = torch.empty(M, K, dtype=torch.int32, device=x.device)
    grid = (triton.cdiv(M, R),)
    _k[grid](x, w, idx, M, R=R, E=E, K=K, num_warps=warps)
    return w, idx


def graph_ms(fn, n_inner=10, rounds=20):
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
                   "triton": triton.__version__}, "results": {}}
    for M in (128, 8192):
        x = G.make_inputs(M, E=E, seed=0)
        rw, ri = G.reference(x, k=K)
        print("\n=== M=%d ===" % M, flush=True)
        best = None
        for R in (1, 2, 4, 8):
            for warps in (1, 2, 4):
                try:
                    w, idx = run_cfg(x, R, warps)
                    torch.cuda.synchronize()
                    ok_set = torch.equal(torch.sort(idx.cpu(), 1).values,
                                         torch.sort(ri, 1).values)
                    ok_ord = torch.equal(idx.cpu(), ri)
                    wd = (w.cpu() - rw).abs().max().item()
                    if not ok_set:
                        print("  R=%d warps=%d  WRONG SET" % (R, warps), flush=True)
                        continue
                    ms = graph_ms(lambda R=R, warps=warps: run_cfg(x, R, warps))
                    key = "R%d_w%d" % (R, warps)
                    out["results"].setdefault("M%d" % M, {})[key] = {
                        "graph_ms": ms, "idx_order_eq": bool(ok_ord),
                        "w_max_abs": wd}
                    print("  R=%d warps=%d  graph=%.6f ms  idx_order_eq=%-5s wdiff=%.2e"
                          % (R, warps, ms, ok_ord, wd), flush=True)
                    if best is None or ms < best[0]:
                        best = (ms, key)
                except Exception as ex:                    # noqa: BLE001
                    print("  R=%d warps=%d FAIL %s: %s"
                          % (R, warps, type(ex).__name__, str(ex)[:60]), flush=True)
        # aiter 参照
        am = graph_ms(lambda: G.gating_topk_softmax(x, k=K))
        out["results"].setdefault("M%d" % M, {})["aiter"] = {"graph_ms": am}
        print("  --- aiter graph = %.6f ms" % am, flush=True)
        if best:
            print("  --- best triton = %s @ %.6f ms  (%.2f× aiter)"
                  % (best[1], best[0], am / best[0]), flush=True)
        out["results"]["M%d" % M]["_best"] = {"cfg": best[1] if best else None,
                                              "graph_ms": best[0] if best else None,
                                              "aiter_graph_ms": am}
        del x

    (ROOT / "results" / "tune_triton.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/tune_triton.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())