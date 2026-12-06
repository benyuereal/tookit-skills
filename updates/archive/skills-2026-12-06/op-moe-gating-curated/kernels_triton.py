#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本卡的两个 Triton kernel（真文件，Triton 的 JIT 需要能读到源码）。

- `_gating_softmax_topk_curated`：softmax + top-k 全融合，单 kernel。
- `_empty_gating_curated`：空 kernel —— **地板锚点**，只量 launch 固定代价。

两者名字都带 `_curated` 后缀：内核函数名撞车会让复测方在同一进程里
被 Triton 的 JIT 缓存串到一起（实测踩过，两个臂的 `_fused_kernel` 签名不同）。
"""
import triton
import triton.language as tl


@triton.jit
def _max_with_index_curated(a_val, a_idx, b_val, b_idx):
    """保留较大值及其列索引；**相等时取较小索引**（与参考实现的 tie-break 一致）。"""
    take_a = (a_val > b_val) | ((a_val == b_val) & (a_idx < b_idx))
    return tl.where(take_a, a_val, b_val), tl.where(take_a, a_idx, b_idx)


@triton.jit
def _gating_softmax_topk_curated(gate_ptr, w_ptr, idx_ptr, M,
                                 E_: tl.constexpr, K_: tl.constexpr,
                                 R: tl.constexpr):
    """probs = softmax(x); w, i = topk(probs, K) 降序；w 不归一化。

    为什么用「一轮一个融合的 (value,index) 归约」而不是 max+argmax 两趟：
    tl.max 与 tl.argmax 是两棵独立的归约树（E=64 时每轮 12 步），
    自定义 combine 把两者带在一棵树里（6 步/轮）。K=8 轮，差 48 步。
    """
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rm = rows < M
    cols = tl.arange(0, E_)
    kk = tl.arange(0, K_)

    x = tl.load(gate_ptr + rows[:, None] * E_ + cols[None, :],
                mask=rm[:, None], other=float("-inf")).to(tl.float32)
    mx = tl.max(x, axis=1)
    e = tl.exp(x - mx[:, None])
    p = e / tl.sum(e, axis=1)[:, None]

    vals = p
    colidx = tl.zeros((R, 1), dtype=tl.int32) + cols[None, :].to(tl.int32)
    wv = tl.zeros((R, K_), dtype=tl.float32)
    iv = tl.zeros((R, K_), dtype=tl.int32)
    for j in tl.static_range(K_):
        v, ai = tl.reduce((vals, colidx), 1, _max_with_index_curated)
        vr = tl.reshape(v, (R,))
        ar = tl.reshape(ai, (R,))
        wv = tl.where(kk[None, :] == j, vr[:, None], wv)
        iv = tl.where(kk[None, :] == j, ar[:, None], iv)
        vals = tl.where(colidx == ar[:, None], float("-inf"), vals)

    off = rows[:, None] * K_ + kk[None, :]
    tl.store(w_ptr + off, wv, mask=rm[:, None])
    tl.store(idx_ptr + off, iv, mask=rm[:, None])


@triton.jit
def _empty_gating_curated(gate_ptr, w_ptr, M, R: tl.constexpr):
    """空 kernel：不做任何有效工作，只付 launch 代价。

    给一个 `pid >= 0` 的早退分支，保证编译器不把整个 kernel 优化掉、
    但每个 program 都立即返回 —— 量到的就是「派发一次 kernel」的固定代价。
    """
    pid = tl.program_id(0)
    if pid >= 0:
        return
    rows = pid * R + tl.arange(0, R)
    tl.store(w_ptr + rows, tl.zeros((R,), dtype=tl.float32), mask=rows < M)