#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自写 Triton gating kernel：一 kernel 完成 softmax + top-k，验证 aiter 的
~10 µs 设备侧固定代价是该算子固有的，还是那个实现的属性。

算法（每行一个 program）：
  1. 读 64 个 logits → 减 max → exp → 除以 sum   （softmax）
  2. 重复 k 次 argmax，每次把选中的位置置 -inf     （top-k，降序自然成立）
  3. 写 weights（原始概率，不归一化）与 indices

E=64 固定 ⇒ 一个 wave64 处理一行，整行驻留寄存器，无 LDS 往返。

用法：
    python3 -I scripts/triton_gating.py --check         # 只做正确性
    python3 -I scripts/triton_gating.py                 # 正确性 + 计时
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

E_CONST = 64
K_CONST = 8


@triton.jit
def _gating_softmax_topk_kernel(
    g_ptr, w_ptr, i_ptr,
    E: tl.constexpr, K: tl.constexpr,
):
    """一行一个 program：softmax → 重复 argmax 取 top-k。"""
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(g_ptr + row * E + offs)
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s

    for i in tl.static_range(K):
        idx = tl.argmax(p, 0)
        val = tl.max(p, 0)
        tl.store(w_ptr + row * K + i, val)
        tl.store(i_ptr + row * K + i, idx.to(tl.int32))
        p = tl.where(offs == idx, float("-inf"), p)


def gating_triton(gating_output, k=K_CONST, need_renorm=False):
    """入口（与 aiter 版同签名）。M×64 固定 E=64，走专用 kernel；
    其它 E 回退到 torch 分步（本机 E 固定在 64，回退只为不静默算错）。"""
    M, E = gating_output.shape
    if E != E_CONST or k != K_CONST:
        raise ValueError("本 kernel 专用于 E=%d k=%d，收到 E=%d k=%d"
                         % (E_CONST, K_CONST, E, k))
    w = torch.empty(M, k, dtype=torch.float32, device=gating_output.device)
    idx = torch.empty(M, k, dtype=torch.int32, device=gating_output.device)
    _gating_softmax_topk_kernel[(M,)](
        gating_output, w, idx, E=E_CONST, K=K_CONST, num_warps=1)
    if need_renorm:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, idx


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="只做正确性，不计时")
    a = p.parse_args(argv)

    import gating_impl as G
    from timing import EventTimer

    out = {"env": {"device": torch.cuda.get_device_name(0),
                   "torch": torch.__version__, "triton": triton.__version__},
           "correctness": {}, "timing": {}}

    for M in (128, 8192):
        x = G.make_inputs(M, E=64, seed=0)
        rw, ri = G.reference(x, k=8)
        w, idx = gating_triton(x, k=8)
        torch.cuda.synchronize()
        wc, ic = w.cpu(), idx.cpu()
        # torch.topk 在 fp32 上对随机数据无并列 ⇒ 顺序也应一致
        idx_eq = torch.equal(ic, ri)
        idx_set_eq = torch.equal(torch.sort(ic, 1).values, torch.sort(ri, 1).values)
        wdiff = (wc - rw).abs().max().item()
        rel = (wc - rw).abs().max().item() / rw.abs().max().item()
        print("M=%-5d idx_order_eq=%-5s idx_set_eq=%-5s  w_maxabs=%.3e  w_rel=%.3e"
              % (M, idx_eq, idx_set_eq, wdiff, rel), flush=True)
        out["correctness"]["M%d" % M] = {
            "idx_order_eq": bool(idx_eq), "idx_set_eq": bool(idx_set_eq),
            "w_max_abs": wdiff, "w_rel": rel}

        if not a.check:
            for name, fn in (("triton", gating_triton), ("aiter", G.gating_topk_softmax)):
                st = EventTimer().measure(lambda f=fn: f(x, k=8), warmup=10, iters=50)
                out["timing"]["M%d/%s" % (M, name)] = {
                    "median_ms": st["median_ms"], "min_ms": st["min_ms"]}
                print("  %-8s median=%.6f ms  min=%.6f ms"
                      % (name, st["median_ms"], st["min_ms"]), flush=True)
        del x

    if not a.check:
        (ROOT / "results" / "triton_gating.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n✓ results/triton_gating.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())