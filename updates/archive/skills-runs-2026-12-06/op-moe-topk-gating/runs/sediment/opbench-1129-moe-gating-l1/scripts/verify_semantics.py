#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""语义校验：确认所选实现真的符合题面，而不是"能跑就算"。

题面两个易错点，逐条验：
  ① topk_weights 是 softmax 后的**原始概率**，不除以 top-k 之和
     → 反证：need_renorm=True 时 wsum 恒为 1.0，与题面不符；必须传 False
  ② top-k 在 softmax **之后**取
     → 反证：若先 topk 再 softmax（只在 k 个上做），权重和恒为 1，同样不符

参考用 **CPU fp64**，与 GPU 实现不共享任何代码路径。
索引是离散量 ⇒ 逐位比较，不用容差。

复跑：python3 -I scripts/verify_semantics.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import gating_impl as G                      # noqa: E402

E, K = 64, 8


def ref_cpu_fp64(x, k):
    xd = x.detach().float().cpu().double()
    p = torch.softmax(xd, dim=-1)
    v, i = torch.topk(p, k, dim=-1, largest=True, sorted=True)
    return v.float(), i.to(torch.int32)


def alt_wrong_order(x, k):
    """反例：先 topk 再 softmax（题面**不**允许的顺序）。"""
    v, i = torch.topk(x, k, dim=-1, largest=True, sorted=True)
    return torch.softmax(v, dim=-1), i.to(torch.int32)


def main():
    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__}, "tiers": {}}
    for M in (128, 8192):
        torch.manual_seed(0)
        x = torch.randn(M, E, device="cuda", dtype=torch.float32)
        rw, ri = ref_cpu_fp64(x, K)

        w, idx = G.gating_topk_softmax(x, k=K, need_renorm=False)
        torch.cuda.synchronize()
        wc, ic = w.cpu().float(), idx.cpu()

        idx_order_eq = torch.equal(ic, ri)
        idx_set_eq = torch.equal(torch.sort(ic, 1).values, torch.sort(ri, 1).values)
        w_abs = (wc - rw).abs().max().item()
        w_rel = w_abs / rw.max().item()
        # 题面语义：和不等于 1（未归一化）
        rowsum = wc.sum(1)
        not_normalized = bool(rowsum.max().item() < 0.999)

        # 反证 1：need_renorm=True 会归一化
        wr, _ = G.gating_topk_softmax(x, k=K, need_renorm=True)
        torch.cuda.synchronize()
        renorm_sum = wr.cpu().float().sum(1)
        renorm_is_one = bool((renorm_sum - 1.0).abs().max().item() < 1e-5)

        # 反证 2：先 topk 后 softmax 得到的权重和恒为 1
        aw, ai = alt_wrong_order(x, K)
        alt_sum = aw.cpu().sum(1)
        alt_is_one = bool((alt_sum - 1.0).abs().max().item() < 1e-5)
        alt_idx_eq = torch.equal(ai.cpu(), ri)

        print("\n=== M=%d E=%d k=%d ===" % (M, E, K), flush=True)
        print("  idx_order_eq (逐位)        = %s" % idx_order_eq, flush=True)
        print("  idx_set_eq  (集合)         = %s" % idx_set_eq, flush=True)
        print("  weights max_abs vs fp64    = %.3e  (rel %.3e)" % (w_abs, w_rel), flush=True)
        print("  权重和范围                 = [%.6f, %.6f]  ⇒ 未归一化=%s"
              % (rowsum.min().item(), rowsum.max().item(), not_normalized), flush=True)
        print("  [反证1] need_renorm=True 权重和恒为1 = %s" % renorm_is_one, flush=True)
        print("  [反证2] 先topk后softmax 权重和恒为1  = %s（索引仍相同=%s）"
              % (alt_is_one, alt_idx_eq), flush=True)

        ok = idx_set_eq and (w_rel < 1e-6) and not_normalized
        out["tiers"]["M%d" % M] = {
            "idx_order_eq": bool(idx_order_eq), "idx_set_eq": bool(idx_set_eq),
            "w_max_abs": w_abs, "w_rel": w_rel,
            "rowsum_min": rowsum.min().item(), "rowsum_max": rowsum.max().item(),
            "not_normalized": not_normalized,
            "renorm_true_gives_sum_one": renorm_is_one,
            "topk_then_softmax_gives_sum_one": alt_is_one,
            "passes_task_semantics": bool(ok)}
        print("  ⇒ 符合题面语义: %s" % ok, flush=True)
        del x

    (ROOT / "results" / "verify_semantics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✓ results/verify_semantics.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())