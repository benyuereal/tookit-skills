import math

import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    bw_peak_gbs,
)
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["kv_len", "batch", "heads", "head_dim",
             "block_size", "num_split", "warps"],
    "peak": "bf16",
    "bound": "memory",
}
PEAK_BW_GBS = bw_peak_gbs("rw_2to1")   # decode 读主导但含 out 写（2 读 1 写档）
PEAK_TF_BF16 = 279.0       # constants.yaml:compute.bf16_gemm_peak_tf（仅作算力地板对照）
W_HALF = 288.0             # 半饱和波数
U_REF = 0.031              # head_dim=128 时的饱和上限
D_REF = 128.0              # U_REF 对应的 head_dim
D_EXP = 1.7                # 单块读粒度对饱和上限的指数
U_CAP = 0.85               # 饱和上限的硬天花板（再高就不是 decode 能到的区间）
_ANCHORS = [
    {"src": "cases/006-mla-decode-absorb", "kernel": "mla-absorb",
     "heads": 32, "head_dim": 576, "block_size": 64, "kv_len": 8192,
     "points": {"batch=1": 0.073, "batch=8": 0.259, "batch=32": 0.353}},
    {"src": "cases/006-mla-decode-absorb", "kernel": "mla-absorb",
     "heads": 32, "head_dim": 576, "block_size": 64, "batch": 8,
     "points": {"kv=2048": 0.128, "kv=8192": 0.259,
                "kv=16384": 0.312, "kv=32768": 0.345}},
    {"src": "cases/008-paged-decode-ceiling", "kernel": "paged (flash_attn)",
     "heads": 32, "head_dim": 128, "block_size": 64, "kv_len": 8192,
     "points": {"batch=1": 0.006, "batch=8": 0.021,
                "batch=32": 0.027, "batch=64": 0.029}},
]
def _grid(kv_len, batch, heads, block_size, num_split):
    """并行块数：batch × heads × KV 块数 × split。"""
    n_blocks = (kv_len + block_size - 1) // block_size
    return batch * heads * n_blocks * num_split
def _legality(kv_len, batch, heads, head_dim, block_size, num_split):
    """硬约束。任一条不过 → illegal，并给出具体数字。"""
    errs = []
    if block_size <= 0:
        errs.append("block_size=%d 必须为正（分块数会除零）" % block_size)
    if kv_len < block_size:
        errs.append("kv_len=%d < block_size=%d（一个 KV 块都装不满，grid 无意义）"
                    % (kv_len, block_size))
    if head_dim % 8 != 0:
        errs.append("head_dim=%d 不是 8 的倍数（向量化读会退化为标量）" % head_dim)
    if batch <= 0 or heads <= 0:
        errs.append("batch=%d / heads=%d 必须为正" % (batch, heads))
    if num_split <= 0:
        errs.append("num_split=%d 必须 >= 1" % num_split)
    if kv_len <= 0:
        errs.append("kv_len=%d 必须为正" % kv_len)
    return errs
def _u_ceiling(head_dim):
    """单块读粒度决定的饱和上限。D=128 → 0.031；D=576 → ~0.40。"""
    return min(U_CAP, U_REF * (float(head_dim) / D_REF) ** D_EXP)
def _predict_util(grid, head_dim):
    waves = grid / float(CU_COUNT)
    fill = waves / (waves + W_HALF) if waves > 0 else 0.0
    u = _u_ceiling(head_dim) * fill
    why = ("并行波数 W=grid/CU=%.1f ⇒ 填充率 W/(W+%.0f)=%.3f；"
           "单块读粒度上限 U_ceil(head_dim=%d)=%.3f"
           % (waves, W_HALF, fill, head_dim, _u_ceiling(head_dim)))
    return u, why, waves, fill
def analyze(kv_len, batch, heads, head_dim, block_size=64,
            num_split=1, warps=4, dtype_bytes=2):
    errs = _legality(kv_len, batch, heads, head_dim, block_size, num_split)
    grid = _grid(kv_len, batch, heads, block_size, num_split) if block_size > 0 else None
    bytes_ = 2 * batch * heads * kv_len * head_dim * dtype_bytes
    flops = 4 * batch * heads * kv_len * head_dim
    t_memory_us = bytes_ / (PEAK_BW_GBS * 1e9) * 1e6
    t_compute_us = flops / (PEAK_TF_BF16 * 1e12) * 1e6
    t_floor_us = max(t_memory_us, t_compute_us)
    ai = flops / bytes_ if bytes_ else 0.0
    out = {
        "kv_len": kv_len, "batch": batch, "heads": heads, "head_dim": head_dim,
        "design": {"block_size": block_size, "num_split": num_split,
                   "warps": warps, "dtype_bytes": dtype_bytes},
        "grid": grid,
        "bytes": bytes_, "flops": flops, "ai": round(ai, 2),
        "bound": "compute" if t_compute_us > t_memory_us else "memory",
        "t_memory_us": round(t_memory_us, 1),
        "t_compute_us": round(t_compute_us, 1),
        "t_floor_us": round(t_floor_us, 1),
        "calibration": {
            "formula": ("util = U_ceiling(head_dim) * W/(W+%d); "
                        "W = grid/%d; U_ceiling = min(%.2f, %.4f*(head_dim/%d)^%.1f)"
                        % (int(W_HALF), CU_COUNT, U_CAP, U_REF, int(D_REF), D_EXP)),
            "anchors": _ANCHORS,
        },
        "model_limit": (
            "经验式，从 11 个同机实测点反推（case 006 mla-absorb ×7 + "
            "case 008 paged ×4）。只建模「并行波数」与「单块读粒度」；"
            "kernel 调度策略、paged 间接寻址开销、L2 命中、block_table 读全没建模。"
            "head_dim 是代理变量（混入了 paged vs mla 的实现质量差），不是机制。"
            "warps 不参与预测。只能给量级，不能当预测即事实。"),
    }
    if errs:
        out["illegal"] = True
        out["reject_reason"] = errs
        out["confidence"] = "none"
        return out
    assert grid is not None  # errs 为空 ⇒ block_size > 0 ⇒ grid 已算
    util, why, waves, fill = _predict_util(grid, head_dim)
    out["predicted_util"] = round(util, 3)
    out["predicted_us"] = round(t_floor_us / util, 1) if util else None
    out["predicted_reason"] = why
    if grid < CU_COUNT:
        out["low_parallelism"] = True
        out["low_parallelism_note"] = (
            "请检查并行度：grid=%d < CU 数 %d —— 有 CU 完全空闲；"
            "调大 batch/heads 或 num_split，否则带宽永远吃不满。" % (grid, CU_COUNT))
    else:
        out["low_parallelism"] = False
        if fill < 0.5:
            out["low_parallelism_note"] = (
                "grid=%d 已过 CU 数，但 W=%.1f < 半饱和波数 %.0f —— "
                "并行度仍是主要瓶颈，num_split 有效。" % (grid, waves, W_HALF))
    covered = (heads == 32 and head_dim in (128, 576) and block_size == 64)
    out["confidence"] = "medium" if covered else "low"
    out["illegal"] = False
    return out