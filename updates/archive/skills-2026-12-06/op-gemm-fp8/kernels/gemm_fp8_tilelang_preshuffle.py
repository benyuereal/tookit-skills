#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import inspect

import tilelang
import tilelang.language as T

# 本机实测 float8_e4m3fn 逐位精确；不在这里做运行时探测（探测本身依赖
# T.Tensor 的构造语义，跨版本不稳，反而多一个失败点）。
FP8 = "float8_e4m3fn"

def _gemm_takes_k_pack():
    """T.gemm 是否暴露 k_pack 参数（hygon fork 有，上游可能没有）。"""
    try:
        return "k_pack" in inspect.signature(T.gemm).parameters
    except (TypeError, ValueError):
        return False

_GEMM_WANTS_K_PACK = _gemm_takes_k_pack()

def _tile_cfg(M):
    """按 M 档选 tile：M 小是带宽型，block_M 压小别浪费 CTA。"""
    if M <= 64:
        return dict(block_M=64, block_N=128, block_K=64, num_stages=2, threads=256)
    return dict(block_M=128, block_N=128, block_K=64, num_stages=3, threads=256)

def _make_prim(M, N, K, bM, bN, bK, stages, threads, with_k_pack):
    if with_k_pack:
        @T.prim_func
        def main(A: T.Tensor((M, K), FP8),
                 Bt: T.Tensor((N, K), FP8),
                 C: T.Tensor((M, N), "bfloat16")):
            with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), threads=threads) as (bx, by):
                A_s = T.alloc_shared((bM, bK), FP8)
                B_s = T.alloc_shared((bN, bK), FP8)
                C_l = T.alloc_fragment((bM, bN), "float32")
                T.clear(C_l)
                for ko in T.Pipelined(T.ceildiv(K, bK), num_stages=stages):
                    T.copy(A[by * bM, ko * bK], A_s)
                    T.copy(Bt[bx * bN, ko * bK], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True, k_pack=2)
                T.copy(C_l, C[by * bM, bx * bN])
    else:
        @T.prim_func
        def main(A: T.Tensor((M, K), FP8),
                 Bt: T.Tensor((N, K), FP8),
                 C: T.Tensor((M, N), "bfloat16")):
            with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), threads=threads) as (bx, by):
                A_s = T.alloc_shared((bM, bK), FP8)
                B_s = T.alloc_shared((bN, bK), FP8)
                C_l = T.alloc_fragment((bM, bN), "float32")
                T.clear(C_l)
                for ko in T.Pipelined(T.ceildiv(K, bK), num_stages=stages):
                    T.copy(A[by * bM, ko * bK], A_s)
                    T.copy(Bt[bx * bN, ko * bK], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, C[by * bM, bx * bN])
    return main

def build(M, N, K):
    """编译并返回 JIT kernel。签名 (A[M,K], Bt[N,K]) -> C[M,N] bf16。"""
    M, N, K = int(M), int(N), int(K)
    cfg = _tile_cfg(M)
    func = _make_prim(M, N, K, cfg["block_M"], cfg["block_N"], cfg["block_K"],
                      cfg["num_stages"], cfg["threads"], _GEMM_WANTS_K_PACK)

    # target：gfx938 上优先显式 "hip"；部分版本只认 "auto" 或要求缺省。
    last = None
    for target in ("hip", "auto", None):
        try:
            if target is None:
                return tilelang.compile(func, out_idx=[2])
            return tilelang.compile(func, out_idx=[2], target=target)
        except Exception as e:  # 编译/后端错误原样上报，不吞
            last = e
    raise RuntimeError(
        "tilelang compile 失败（target=hip/auto/缺省 都试过）：%r。"
        "fp8 dtype=%s, k_pack=%s。本机 tilelang 为 hygon fork（editable 指向 "
        "/workspace/tilelang-hygon），若该目录对当前 uid 不可读则先解决权限。"
        % (last, FP8, _GEMM_WANTS_K_PACK))
