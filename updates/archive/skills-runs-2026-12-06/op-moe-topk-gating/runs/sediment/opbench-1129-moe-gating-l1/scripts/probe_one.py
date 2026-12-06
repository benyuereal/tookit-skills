#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单实现探针（一次只跑一个，避免一个 VMFault 带走整轮）。

用法：
    python3 -I scripts/probe_one.py aiter_topk_softmax --M 128
    python3 -I scripts/probe_one.py aiter_topk_softmax_renorm --M 128
    python3 -I scripts/probe_one.py aiter_moe_c_topk_softmax --M 128
    python3 -I scripts/probe_one.py lightop_moe_fused_gate --M 128
    python3 -I scripts/probe_one.py torch_split --M 128

每个实现单独进程跑。

**本机坑（2026-11-29 实测）**：`torch.gather(w, 1, idx)` 在 gfx938 上直接
VMFault（kernel `_scatter_gather_elementwise_kernel`），与实现本身无关。
所以这里**不用 gather**：权重比较直接按"降序 k 个概率"逐位比（两边都是
descending topk，顺序一致时逐元素相等即等价）。
"""
import argparse
import sys

import torch

E, K = 64, 8


def _ref(g, k):
    p = torch.softmax(g.float(), dim=-1)
    v, i = torch.topk(p, k, dim=-1, largest=True, sorted=True)
    return v, i.to(torch.int32)


def _report(tag, w, idx, rw, ri):
    """比较口径：
    - idx_set_eq   : 每行 k 个索引的**集合**一致（题目只要求选出同一批专家）
    - idx_order_eq : 索引**顺序**也一致（排序稳定性）
    - w_maxdiff    : 权重逐元素比（两边都是降序 topk ⇒ 同一顺序可直接减）
    """
    idx_c, ri_c = idx.cpu(), ri.cpu()
    idx_set_eq = torch.equal(torch.sort(idx_c, 1).values, torch.sort(ri_c, 1).values)
    idx_order_eq = torch.equal(idx_c, ri_c)
    w_c, rw_c = w.cpu().float(), rw.cpu().float()
    wdiff = (w_c - rw_c).abs().max().item()
    print("[OK] %s" % tag, flush=True)
    print("  idx_set_eq       = %s" % idx_set_eq, flush=True)
    print("  idx_order_eq     = %s" % idx_order_eq, flush=True)
    print("  w_maxdiff_vs_ref = %.3e" % wdiff, flush=True)
    print("  row0 idx = %s" % idx_c[0].tolist(), flush=True)
    print("  row0 w   = %s" % [round(x, 6) for x in w_c[0].tolist()], flush=True)
    print("  row0 wsum= %.6f   ref wsum=%.6f"
          % (w_c[0].sum().item(), rw_c[0].sum().item()), flush=True)
    print("  all-rows wsum in [%.6f, %.6f]"
          % (w_c.sum(1).min().item(), w_c.sum(1).max().item()), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("impl")
    p.add_argument("--M", type=int, default=128)
    a = p.parse_args(argv)

    M = a.M
    torch.manual_seed(0)
    g = torch.randn(M, E, device="cuda", dtype=torch.float32)
    rw, ri = _ref(g, K)
    print("shape M=%d E=%d K=%d  gating_dtype=%s" % (M, E, K, g.dtype), flush=True)

    if a.impl == "torch_split":
        prob = torch.softmax(g, dim=-1)
        v, i = torch.topk(prob, K, dim=-1, largest=True, sorted=True)
        _report("torch.softmax + torch.topk (2 kernels)", v, i.to(torch.int32), rw, ri)
        return 0

    w = torch.empty(M, K, device="cuda", dtype=torch.float32)
    idx = torch.empty(M, K, device="cuda", dtype=torch.int32)
    tei = torch.empty(M, K, device="cuda", dtype=torch.int32)

    if a.impl == "aiter_topk_softmax":
        import aiter
        w.fill_(float("nan")); idx.fill_(-1); tei.fill_(-1)
        aiter.topk_softmax(w, idx, tei, g, False)
        torch.cuda.synchronize()
        _report("aiter.topk_softmax(w,idx,tei,g,need_renorm=False)", w, idx, rw, ri)
        return 0

    if a.impl == "aiter_topk_softmax_renorm":
        import aiter
        w.fill_(float("nan")); idx.fill_(-1); tei.fill_(-1)
        aiter.topk_softmax(w, idx, tei, g, True)
        torch.cuda.synchronize()
        _report("aiter.topk_softmax(...,need_renorm=True)", w, idx, rw, ri)
        return 0

    if a.impl == "aiter_moe_c_topk_softmax":
        import aiter
        w.fill_(float("nan")); idx.fill_(-1); tei.fill_(-1)
        aiter.moe_c_topk_softmax(w, idx, tei, g)
        torch.cuda.synchronize()
        _report("aiter.moe_c_topk_softmax(w,idx,tei,g)", w, idx, rw, ri)
        return 0

    if a.impl == "lightop_moe_fused_gate":
        import lightop
        bias = torch.zeros(E, device="cuda", dtype=torch.float32)
        out = lightop.moe_fused_gate(g, bias, 1, 1, K, 0, 1.0)
        torch.cuda.synchronize()
        if isinstance(out, (tuple, list)):
            desc = [type(x).__name__ + str(tuple(x.shape)) for x in out]
        else:
            desc = type(out).__name__ + str(tuple(out.shape))
        print("[OK] lightop.moe_fused_gate -> %s" % (desc,), flush=True)
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            _report("lightop.moe_fused_gate", out[0].float(),
                    out[1].to(torch.int32), rw, ri)
        return 0

    print("未知 impl %r" % a.impl, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())