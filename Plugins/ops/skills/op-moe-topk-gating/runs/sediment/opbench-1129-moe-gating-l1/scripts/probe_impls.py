#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：把候选实现的正确性（对 fp32 参考）与可调用签名打出来。

只回答"能不能用、算得对不对"，不做计时（计时在 bench_std.py）。
用法：python3 -I scripts/probe_impls.py
"""
import torch

E, K = 64, 8


def _ref(g, k):
    """fp32 参考：softmax 后 topk，权重是原始概率（不归一化）。"""
    p = torch.softmax(g.float(), dim=-1)
    v, i = torch.topk(p, k, dim=-1, largest=True, sorted=True)
    return v, i.to(torch.int32)


def _cmp(tag, w, idx, rw, ri):
    """比较：权重按参考索引取值比数值；索引比"集合"和"顺序"两种口径。"""
    idx_sorted_eq = torch.equal(idx.sort(1).values, ri.sort(1).values)
    idx_order_eq = torch.equal(idx, ri)
    wdiff = (torch.gather(w, 1, ri.long()) - rw).abs().max().item()
    print("  %-34s idx_set_eq=%-5s idx_order_eq=%-5s w_maxdiff=%.3e"
          % (tag, idx_sorted_eq, idx_order_eq, wdiff))
    return idx_sorted_eq, wdiff


def main():
    import aiter
    import lightop

    for M in (128, 8192):
        print("\n===== M=%d E=%d K=%d =====" % (M, E, K))
        g = torch.randn(M, E, device="cuda", dtype=torch.float32)
        rw, ri = _ref(g, K)

        # --- aiter.topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output, need_renorm)
        w = torch.empty(M, K, device="cuda", dtype=torch.float32)
        idx = torch.empty(M, K, device="cuda", dtype=torch.int32)
        tei = torch.empty(M, K, device="cuda", dtype=torch.int32)
        try:
            w.fill_(float("nan")); idx.fill_(-1)
            aiter.topk_softmax(w, idx, tei, g, False)
            torch.cuda.synchronize()
            _cmp("aiter.topk_softmax(...,False)", w, idx, rw, ri)
            print("    row0 idx=%s" % idx[0].tolist())
            print("    row0 w  =%s" % [round(x, 6) for x in w[0].tolist()])
            print("    row0 wsum=%.6f (ref %.6f)" % (w[0].sum().item(), rw[0].sum().item()))
        except Exception as e:                                    # noqa: BLE001
            print("  aiter.topk_softmax FAIL %s: %s" % (type(e).__name__, e))

        # --- aiter.topk_softmax(..., True) 归一化分支（题目要求**不**归一化，这里只为看差异）
        try:
            w.fill_(float("nan")); idx.fill_(-1)
            aiter.topk_softmax(w, idx, tei, g, True)
            torch.cuda.synchronize()
            _cmp("aiter.topk_softmax(...,True)", w, idx, rw, ri)
            print("    row0 wsum=%.6f" % w[0].sum().item())
        except Exception as e:                                    # noqa: BLE001
            print("  aiter.topk_softmax renorm FAIL %s: %s" % (type(e).__name__, e))

        # --- aiter.moe_c_topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output)
        try:
            w.fill_(float("nan")); idx.fill_(-1)
            aiter.moe_c_topk_softmax(w, idx, tei, g)
            torch.cuda.synchronize()
            _cmp("aiter.moe_c_topk_softmax", w, idx, rw, ri)
            print("    row0 wsum=%.6f" % w[0].sum().item())
        except Exception as e:                                    # noqa: BLE001
            print("  aiter.moe_c_topk_softmax FAIL %s: %s" % (type(e).__name__, e))

        # --- lightop.moe_fused_gate: 语义是 group-topk + 归一化，先看签名能否对上 E=64,k=8
        try:
            bias = torch.zeros(E, device="cuda", dtype=torch.float32)
            out = lightop.moe_fused_gate(g, bias, 1, 1, K, 0, 1.0)
            torch.cuda.synchronize()
            if isinstance(out, (tuple, list)):
                desc = [type(x).__name__ + str(tuple(x.shape)) for x in out]
            else:
                desc = type(out).__name__ + str(tuple(out.shape))
            print("  lightop.moe_fused_gate OK -> %s" % (desc,))
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                _cmp("lightop.moe_fused_gate", out[0].float(), out[1].to(torch.int32), rw, ri)
                print("    row0 wsum=%.6f" % out[0][0].sum().item())
        except Exception as e:                                    # noqa: BLE001
            print("  lightop.moe_fused_gate FAIL %s: %s" % (type(e).__name__, e))

        # --- torch 分步（作为"朴素实现"参照，量它离融合实现多远）
        try:
            p = torch.softmax(g, dim=-1)
            v, i = torch.topk(p, K, dim=-1, largest=True, sorted=True)
            _cmp("torch.softmax+torch.topk", v, i.to(torch.int32), rw, ri)
        except Exception as e:                                    # noqa: BLE001
            print("  torch split FAIL %s: %s" % (type(e).__name__, e))


if __name__ == "__main__":
    main()