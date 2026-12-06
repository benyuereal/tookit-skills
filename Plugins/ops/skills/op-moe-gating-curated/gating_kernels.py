#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付入口用的 Triton kernel（真文件 —— Triton 的 JIT 从源码文件读 AST）。

三个 top-k 算法按 M 选，理由都是**实测**（本机 gfx938，报告快照见 updates/archive/skills-2026-12-06/op-moe-gating-curated-report.md）：

  `gating_sort_topk_deliver`     一次 bitonic sort（E=64 时 1 棵树）
  `gating_rounds_topk_deliver`   K 轮 (max, argmax) —— 两棵独立归约树
  `gating_fused_reduce_deliver`  K 轮融合 (value,index) —— 一棵树，步数减半

小 M 时差别在 launch 里被淹没；大 M（≥8192）时归约树步数是可见项，
融合版比 sort 版省 ~15%。

内核名带 `_deliver` 后缀：通用名（`_fused_kernel`）会让复测方在同一进程里
先后加载两个臂时撞 Triton 的 JIT 缓存（实测踩过），所以这里显式唯一化。
"""
import triton
import triton.language as tl


@triton.jit
def _load_probs_deliver(gate_ptr, rows, rm, cols, E_):
    """读一行 logits 并算 softmax —— 三个 kernel 共用的同一段数学。

    `other=-inf` 让 padding 行在所有归约里都输掉，不会污染 top-k。
    """
    x = tl.load(gate_ptr + rows[:, None] * E_ + cols[None, :],
                mask=rm[:, None], other=float("-inf")).to(tl.float32)
    mx = tl.max(x, axis=1)
    e = tl.exp(x - mx[:, None])
    return e / tl.sum(e, axis=1)[:, None]


@triton.jit
def _max_with_index_deliver(a_val, a_idx, b_val, b_idx):
    """带索引的最大值归约；**相等时取较小索引**（与参考实现的 tie-break 一致）。"""
    take_a = (a_val > b_val) | ((a_val == b_val) & (a_idx < b_idx))
    return tl.where(take_a, a_val, b_val), tl.where(take_a, a_idx, b_idx)


# ---------------------------------------------------------------- A: sort
@triton.jit
def gating_sort_topk_deliver(gate_ptr, w_ptr, idx_ptr, M,
                             R: tl.constexpr, E_: tl.constexpr, K_: tl.constexpr):
    """一次 bitonic sort 全行，取前 K；索引靠等值回查（同值取较小索引）。"""
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rm = rows < M
    cols = tl.arange(0, E_)
    kk = tl.arange(0, K_)

    p = _load_probs_deliver(gate_ptr, rows, rm, cols, E_)

    sv = tl.sort(p, dim=1, descending=True)
    keep = cols[None, :] < K_
    wv = tl.sum(tl.where(keep & (cols[None, :] == kk[:, None]),
                         sv[:, None, :], 0.0), axis=2)
    eq = p[:, None, :] == wv[:, :, None]
    iv = tl.min(tl.where(eq, cols[None, None, :], E_), axis=2)

    off = rows[:, None] * K_ + kk[None, :]
    tl.store(w_ptr + off, wv, mask=rm[:, None])
    tl.store(idx_ptr + off, iv.to(tl.int32), mask=rm[:, None])


# ------------------------------------------------- B: K rounds max+argmax
@triton.jit
def gating_rounds_topk_deliver(gate_ptr, w_ptr, idx_ptr, M,
                               R: tl.constexpr, E_: tl.constexpr, K_: tl.constexpr):
    """K 轮：每轮取 max 与 argmax，然后把该列掩成 -inf。两棵独立归约树。"""
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rm = rows < M
    cols = tl.arange(0, E_)
    kk = tl.arange(0, K_)

    vals = _load_probs_deliver(gate_ptr, rows, rm, cols, E_)

    wv = tl.zeros((R, K_), dtype=tl.float32)
    iv = tl.zeros((R, K_), dtype=tl.int32)
    for j in tl.static_range(K_):
        v = tl.max(vals, axis=1)
        ai = tl.argmax(vals, axis=1)
        wv = tl.where(kk[None, :] == j, v[:, None], wv)
        iv = tl.where(kk[None, :] == j, ai[:, None], iv)
        vals = tl.where(cols[None, :] == ai[:, None], float("-inf"), vals)

    off = rows[:, None] * K_ + kk[None, :]
    tl.store(w_ptr + off, wv, mask=rm[:, None])
    tl.store(idx_ptr + off, iv, mask=rm[:, None])


# -------------------------------------- C: K rounds fused (value,index) reduce
@triton.jit
def gating_fused_reduce_deliver(gate_ptr, w_ptr, idx_ptr, M,
                                R: tl.constexpr, E_: tl.constexpr, K_: tl.constexpr):
    """K 轮融合 (value,index) 归约 —— 每轮一棵树而不是两棵，步数减半。

    `tl.max` 与 `tl.argmax` 在 E=64 上各要 6 步归约；融合版每轮只要 6 步。
    K=8 轮，差 48 步，这是大 M 档可见的那部分。
    """
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rm = rows < M
    cols = tl.arange(0, E_)
    kk = tl.arange(0, K_)

    vals = _load_probs_deliver(gate_ptr, rows, rm, cols, E_)
    colidx = tl.zeros((R, 1), dtype=tl.int32) + cols[None, :].to(tl.int32)

    wv = tl.zeros((R, K_), dtype=tl.float32)
    iv = tl.zeros((R, K_), dtype=tl.int32)
    for j in tl.static_range(K_):
        v, ai = tl.reduce((vals, colidx), 1, _max_with_index_deliver)
        vr = tl.reshape(v, (R,))
        ar = tl.reshape(ai, (R,))
        wv = tl.where(kk[None, :] == j, vr[:, None], wv)
        iv = tl.where(kk[None, :] == j, ar[:, None], iv)
        vals = tl.where(colidx == ar[:, None], float("-inf"), vals)

    off = rows[:, None] * K_ + kk[None, :]
    tl.store(w_ptr + off, wv, mask=rm[:, None])
    tl.store(idx_ptr + off, iv, mask=rm[:, None])