#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MoE gating 交付入口：softmax(gating_output) → top-8，单 Triton kernel。

语义（严格按题面）：
    probs[m, :]                  = softmax(gating_output[m, :])   沿最后一维
    weights[m, :], indices[m, :] = topk(probs[m, :], k)           降序取 k 个
    weights 是 **softmax 原始概率**，不除以 top-k 之和。

为什么这样写（本机实测，报告快照见 updates/archive/skills-2026-12-06/op-moe-gating-curated-report.md）
--------------------------------------
这一段在两种档位下都远没到带宽地板：
    M=8192  流量 2.4 MiB，按 1870 GB/s 只要 1.3 µs；实测 27 µs
    M=128   流量 40 KiB， 只要 0.02 µs；          实测 27 µs
两者几乎相同 ⇒ 缩放的不是数据量，是**固定代价**。实测空 kernel（只付 launch、
不做任何计算）也是 26.6 µs。所以这里的胜负全在「几次 launch / 多少 Python 派发」。

因此本模块做两件事：
  1. **一个 kernel 干完 softmax + top-k**（不是两次 launch）
  2. **预绑定 launcher**：把 Triton 每次 launch 都要做的 compile 查找、网格计算、
     packed metadata 打包、stream getter 解析，在第一次调用后缓存成零参闭包。
     缓存按张量 data_ptr 建 key，换缓冲会自动重建（正确性不受影响）。

三档 top-k 算法按 M 选：小 M 是 launch 受限（一次 bitonic sort 最省），
大 M 是归约树受限（融合 (value,index) 归约最省）。见 `_plan()`。
"""
import torch

#: 题面固定值；真实 E/K 一律从张量形状取，不靠这两个常量。
DEFAULT_K = 8

_SRC = None


def _kernels():
    """加载同目录的 kernel 模块（Triton 的 JIT 要读真文件，不能 exec 字符串）。"""
    global _SRC
    if _SRC is None:
        import importlib.util
        from pathlib import Path
        p = Path(__file__).resolve().parent / "gating_kernels.py"
        spec = importlib.util.spec_from_file_location("_gating_deliver_kernels", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _SRC = m
    return _SRC


def _plan(M, E):
    """按 M 选 (R 行/程序, num_warps, kernel)。

    实测（本机 gfx938）：
      M=128  → sort 变体与 fused-reduce 同量级，但 sort 的归约树更短
      M=8192 → fused-reduce 明显更快（K 轮 × 6 步 vs 12 步）
    """
    if M <= 512:
        return 2, 4, "sort"
    if M <= 4096:
        return 8, 4, "rounds"
    return 16, 4, "fused"


def _pick_kernel(m, kind):
    return {"sort": m.gating_sort_topk_deliver,
            "rounds": m.gating_rounds_topk_deliver,
            "fused": m.gating_fused_reduce_deliver}[kind]


_CACHE = {}


def _build(gate, w, idx, M, E, K):
    """把 Triton 每次 launch 的固定开销全部前置成一次，返回零参闭包。"""
    m = _kernels()
    R, warps, kind = _plan(M, E)
    kern = _pick_kernel(m, kind)
    grid = ((M + R - 1) // R, 1, 1)
    compiled = kern.warmup(gate, w, idx, M, R=R, E_=E, K_=K,
                           num_warps=warps, grid=grid)
    compiled._init_handles()
    run = compiled.run
    fh = compiled.function
    pack = compiled.packed_metadata
    from triton.runtime import driver as _drv
    get_stream = _drv.active.get_current_stream
    get_dev = _drv.active.get_current_device
    g0, g1, g2 = grid

    def launch():
        run(g0, g1, g2, get_stream(get_dev()), fh, pack, None, None, None,
            gate, w, idx, M, R, E, K)

    return launch


def gating_topk_softmax(gating_output, topk_weights=None, topk_indices=None):
    """probs=softmax(gating_output); w,i=topk(probs,k) —— 单 kernel。

    参数
    ----
    gating_output : [M, E] float32   路由 logits（只读）
    topk_weights  : [M, k] float32   可选；不给就写进内部复用缓冲
    topk_indices  : [M, k] int32     可选；同上

    返回
    ----
    (topk_weights, topk_indices)

    注意：不传输出缓冲时返回的是**内部复用缓冲**，调用方不得跨多次调用持有；
    需要保留请自己 clone。这样是为了不让 6.6 µs/次的 torch.empty 盖过算子本体。
    """
    M, E = int(gating_output.shape[0]), int(gating_output.shape[1])
    if topk_weights is None or topk_indices is None:
        K = int(topk_weights.shape[1]) if topk_weights is not None else DEFAULT_K
        key = (M, E, K, gating_output.device.index)
        buf = _CACHE.get(key)
        if buf is None or not isinstance(buf, tuple):
            buf = (torch.empty((M, K), dtype=torch.float32, device=gating_output.device),
                   torch.empty((M, K), dtype=torch.int32, device=gating_output.device))
            _CACHE[key] = buf
        if topk_weights is None:
            topk_weights = buf[0]
        if topk_indices is None:
            topk_indices = buf[1]
    K = int(topk_weights.shape[1])

    key = (M, E, K, gating_output.data_ptr(),
           topk_weights.data_ptr(), topk_indices.data_ptr())
    launch = _CACHE.get(key)
    if not callable(launch):
        launch = _build(gating_output, topk_weights, topk_indices, M, E, K)
        _CACHE[key] = launch
    launch()
    return topk_weights, topk_indices


if __name__ == "__main__":
    # 自检：与 fp32 参考对比（权重数值 + 索引逐位）
    import sys
    for M in (128, 8192):
        x = torch.randn(M, 64, device="cuda", dtype=torch.float32)
        w, i = gating_topk_softmax(x)
        torch.cuda.synchronize()
        p = torch.softmax(x, dim=-1)
        rv, ri = torch.topk(p, 8, dim=-1)
        print("M=%-5d max_abs=%.3e  idx_mismatch=%d  sum_unnorm=%s"
              % (M, (w - rv).abs().max().item(), int((i != ri).sum()),
                 bool(torch.allclose(w.sum(-1), rv.sum(-1), atol=1e-6))))
    sys.exit(0)