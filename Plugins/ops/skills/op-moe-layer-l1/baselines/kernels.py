"""Fast MoE layer kernels (Triton) for gfx938 / BW1100.

Layout convention
-----------------
Routing produces, for each of the M*TOPK (token, k) assignments, an expert id
and a slot inside that expert's region.  Assignments are stored
"expert-major with per-expert stride CAP":

    pos = expert * CAP + slot        slot in [0, counts[expert])

CAP is a generous host-side constant, so the layout needs no prefix sum and no
device->host sync.  Every GEMM kernel walks the compact ceil(count/BM) blocks
of each expert, so the unused tail of a region costs nothing.

pipeline:
  gate_route   : logits -> softmax -> top2 -> weights, per-expert compaction
  gemm1_swiglu : grouped  x @ [w1;w3]  +  silu(gate)*up   -> h  (expert-major)
  gemm2        : grouped  h @ w2  * weight                -> c3 (token-major)
  combine      : y = c3[2m] + c3[2m+1]                    (weights pre-applied)
"""

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# 1. gate + softmax + top2 + routing
# --------------------------------------------------------------------------- #
@triton.jit
def _gate_route(
    X, GW, WTS, SORTED, COUNTS,
    M, CAP,
    H: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, EP: tl.constexpr,
):
    pid = tl.program_id(0)
    m0 = pid * BM
    offs_m = m0 + tl.arange(0, BM)
    mask_m = offs_m < M

    # logits[m, e] = x[m, :] . gw[e, :]   (gw padded to EP columns)
    offs_e = tl.arange(0, EP)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, EP), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + offs_k
        kmask = kk < H
        x = tl.load(X + offs_m[:, None] * H + kk[None, :],
                    mask=mask_m[:, None] & kmask[None, :], other=0.0)
        g = tl.load(GW + offs_e[None, :] * H + kk[:, None],
                    mask=(offs_e[None, :] < E) & kmask[:, None], other=0.0)
        acc = tl.dot(x, g, acc)

    neg = float("-inf")
    acc = tl.where(offs_e[None, :] < E, acc, neg)
    p = tl.exp(acc - tl.max(acc, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    p = tl.where(offs_e[None, :] < E, p, neg)

    e1 = tl.argmax(p, 1)
    v1 = tl.max(p, 1)
    p2 = tl.where(offs_e[None, :] == e1[:, None], neg, p)
    e2 = tl.argmax(p2, 1)
    v2 = tl.max(p2, 1)

    tid0 = offs_m * TOPK
    s0 = tl.atomic_add(COUNTS + e1, 1, mask=mask_m)
    s1 = tl.atomic_add(COUNTS + e2, 1, mask=mask_m)
    tl.store(WTS + tid0, v1, mask=mask_m)
    tl.store(WTS + tid0 + 1, v2, mask=mask_m)
    tl.store(SORTED + e1 * CAP + s0, tid0, mask=mask_m)
    tl.store(SORTED + e2 * CAP + s1, tid0 + 1, mask=mask_m)


# --------------------------------------------------------------------------- #
# block -> expert mapping, recomputed cheaply in every program (E is tiny)
# --------------------------------------------------------------------------- #
@triton.jit
def _block_map(COUNTS, blk, BM: tl.constexpr, E: tl.constexpr):
    offs_e = tl.arange(0, E)
    c = tl.load(COUNTS + offs_e)
    nb = (c + BM - 1) // BM
    blk_off = tl.cumsum(nb, 0) - nb
    row_off = tl.cumsum(c, 0) - c
    mine = (blk >= blk_off) & (blk < blk_off + nb)
    e = tl.sum(tl.where(mine, offs_e, 0), 0)
    bo = tl.sum(tl.where(offs_e == e, blk_off, 0), 0)
    ro = tl.sum(tl.where(offs_e == e, row_off, 0), 0)
    ce = tl.sum(tl.where(offs_e == e, c, 0), 0)
    ntot = tl.sum(nb, 0)
    return e, bo, ro, ce, ntot


# --------------------------------------------------------------------------- #
# 2. grouped gate/up GEMM with fused SwiGLU
# --------------------------------------------------------------------------- #
@triton.jit
def _gemm1_swiglu(
    X, W13, HOUT, SORTED, COUNTS,
    CAP,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Grouped gate/up GEMM with fused SwiGLU.

    W13 is [E, 2I, H] with rows interleaved as (gate_j, up_j, gate_j+1, ...),
    so one accumulator tile holds both operands of the product and the swiglu
    needs no second pass over the intermediate.
    """
    pid = tl.program_id(0)
    nb_n = (2 * I) // BN
    blk = pid // nb_n
    pn = pid % nb_n

    e, bo, ro, ce, ntot = _block_map(COUNTS, blk, BM, E)
    if blk >= ntot:
        return

    local = (blk - bo) * BM + tl.arange(0, BM)
    pos = e * CAP + (blk - bo) * BM + tl.arange(0, BM)
    valid = local < ce
    tok = tl.load(SORTED + pos, mask=valid, other=0)
    src = tok // TOPK

    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = X + src[:, None] * H + offs_k[None, :]
    b_ptrs = W13 + e * (2 * I) * H + offs_n[None, :] * H + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        # unmasked: every row of the block is a real row of x (the buffers are
        # tail-padded, and sorted ids always point inside the region)
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
    h = g * tl.sigmoid(g) * u
    hn = pn * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(HOUT + pos[:, None] * I + hn[None, :],
             h.to(HOUT.dtype.element_ty), mask=valid[:, None])


# --------------------------------------------------------------------------- #
# 3. grouped down GEMM, weight epilogue, scatter back to token-major
# --------------------------------------------------------------------------- #
@triton.jit
def _gemm2(
    HIN, W2, C3, WTS, SORTED, COUNTS,
    CAP,
    H: tl.constexpr, I: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    nb_n = H // BN
    blk = pid // nb_n
    pn = pid % nb_n

    e, bo, ro, ce, ntot = _block_map(COUNTS, blk, BM, E)
    if blk >= ntot:
        return

    local = (blk - bo) * BM + tl.arange(0, BM)
    pos = e * CAP + (blk - bo) * BM + tl.arange(0, BM)
    valid = local < ce
    tok = tl.load(SORTED + pos, mask=valid, other=0)
    w = tl.load(WTS + tok, mask=valid, other=0.0)

    offs_n = pn * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = HIN + pos[:, None] * I + offs_k[None, :]
    b_ptrs = W2 + e * H * I + offs_n[None, :] * I + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, I, BK):
        a = tl.load(a_ptrs)          # tail-padded buffer, see impl.py
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    acc = acc * w[:, None]
    tl.store(C3 + tok[:, None] * H + offs_n[None, :],
             acc.to(C3.dtype.element_ty), mask=valid[:, None])


# --------------------------------------------------------------------------- #
# 4. combine the TOPK contributions (+ reset routing counters for next call)
# --------------------------------------------------------------------------- #
@triton.jit
def _combine(
    C3, Y, COUNTS,
    M, H: tl.constexpr, TOPK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, E: tl.constexpr,
):
    pid = tl.program_id(0)
    nb_n = H // BN
    pm = pid // nb_n
    pn = pid % nb_n
    if pid == 0:
        tl.store(COUNTS + tl.arange(0, E), tl.zeros((E,), dtype=tl.int32))

    offs_m = pm * BM + tl.arange(0, BM)
    offs_n = pn * BN + tl.arange(0, BN)
    mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        acc += tl.load(C3 + (offs_m * TOPK + k)[:, None] * H + offs_n[None, :],
                       mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(Y + offs_m[:, None] * H + offs_n[None, :],
             acc.to(Y.dtype.element_ty), mask=mask[:, None])
