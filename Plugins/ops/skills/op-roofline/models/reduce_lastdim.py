import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    LDS_BUDGET,
    WAVE_SIZE,
    bw_peak_gbs,
)
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["M", "H", "block_rows", "warps", "vec_width", "reduce_impl"],
    "peak": "bf16",
    "bound": "memory",
}
PEAK_BW_GBS = bw_peak_gbs("rw_1to1")   # bw-ladder 1_rw_1to1（rmsnorm 1读1写 / 2读2写）
MAX_VEC_WIDTH = 4               # dwordx4 已是单指令上限，再大不再加分
REDUCE_ANCHOR = {
    "shfl": (0.811, False,
             "lightop 厂商 HIP：__shfl_down_sync/ds_bpermute，归约全在寄存器"),
    "tilelang": (0.723, True,
                 "tilelang：部分可控，编译器仍插 LDS 做跨 lane 交换"),
    "lds": (0.660, True,
            "triton：归约方式由编译器决定，通常走 LDS 树归约"),
}
_REDUCE_ALIAS = {
    "shfl": "shfl", "shuffle": "shfl", "hip": "shfl", "lightop": "shfl",
    "tilelang": "tilelang", "tile-lang": "tilelang",
    "lds": "lds", "triton": "lds", "lds-tree": "lds",
}
ANCHOR_H = 4096
ANCHOR_WARPS = 4
ANCHOR_VEC = 2
H_EXP = 0.03
WARPS_EXP = 0.08
VEC_EXP = 0.10
BLOCK_ROWS_EXP = 0.03
UTIL_CEILING = 0.95             # 经验式给不出 1.0
def _canon_impl(reduce_impl):
    return _REDUCE_ALIAS.get(str(reduce_impl).strip().lower())
def _reduce_depth(H, warps):
    threads = warps * WAVE_SIZE
    import math
    inner = max(0, int(math.ceil(math.log2(max(1, H / threads))))) if H > threads else 0
    across = max(0, int(math.ceil(math.log2(max(1, warps)))))
    return inner + across
def _resources(H, block_rows, warps, vec_width, reduce_impl, dtype_bytes):
    canon = _canon_impl(reduce_impl)
    anchor = REDUCE_ANCHOR[canon] if canon else REDUCE_ANCHOR["lds"]
    goes_lds = anchor[1]
    lds = block_rows * H * 4 if goes_lds else 0
    threads = warps * WAVE_SIZE
    vecs_per_thread = H // (threads * max(1, vec_width))
    return {
        "lds": lds,
        "reduce_impl": canon,
        "uses_lds": goes_lds,
        "threads": threads,
        "vecs_per_thread": vecs_per_thread,
        "reduce_depth": _reduce_depth(H, warps),
        "lds_note": ("归约全在寄存器（shfl/ds_bpermute），不占 LDS" if not goes_lds
                     else "归约经 LDS：block_rows(=%d) × H(=%d) × 4 B" % (block_rows, H)),
    }
def _legality(M, H, block_rows, warps, vec_width, outputs, reduce_impl, res):
    """硬约束。任一条不过 → illegal，并给出具体数字。"""
    errs = []
    if M <= 0:
        errs.append("M=%r 必须 > 0" % (M,))
    if H <= 0:
        errs.append("H=%r 必须 > 0" % (H,))
    if block_rows <= 0:
        errs.append("block_rows=%r 必须 >= 1（0 行没法活跃）" % (block_rows,))
    if warps <= 0:
        errs.append("warps=%r 必须 >= 1" % (warps,))
    if vec_width <= 0:
        errs.append("vec_width=%r 必须 >= 1" % (vec_width,))
    if H > 0 and (H & (H - 1)) != 0:
        errs.append("H=%d 不是 2 的幂（行内归约树要求 2 的幂，否则要 padding）" % H)
    if H > 0 and vec_width > 0 and H % vec_width != 0:
        errs.append("H=%d 不能被 vec_width=%d 整除（向量化 load 会跨界）" % (H, vec_width))
    if outputs not in (2, 4):
        errs.append("outputs=%r 只支持 2（1读1写）或 4（2读2写，含 residual_out）"
                    % (outputs,))
    if _canon_impl(reduce_impl) is None:
        errs.append("reduce_impl=%r 未知（可选 %s）"
                    % (reduce_impl, sorted(REDUCE_ANCHOR)))
    elif res["lds"] > LDS_BUDGET:
        errs.append("LDS=%d B > %d（block_rows=%d H=%d）"
                    % (res["lds"], LDS_BUDGET, block_rows, H))
    return errs
def _predict_util(res, H, warps, vec_width, block_rows):
    base = REDUCE_ANCHOR[res["reduce_impl"]][0]
    h_eff = (float(H) / ANCHOR_H) ** H_EXP
    h_eff = min(1.06, max(0.82, h_eff))
    w_eff = (float(warps) / ANCHOR_WARPS) ** WARPS_EXP
    w_eff = min(1.08, max(0.90, w_eff))
    v = min(vec_width, MAX_VEC_WIDTH)
    v_eff = (float(v) / ANCHOR_VEC) ** VEC_EXP
    v_eff = min(1.10, max(0.90, v_eff))
    if res["uses_lds"]:
        br_eff = (1.0 / max(1, block_rows)) ** BLOCK_ROWS_EXP
        br_eff = max(0.90, br_eff)
    else:
        br_eff = 1.0
    u = base * h_eff * w_eff * v_eff * br_eff
    u = min(UTIL_CEILING, u)
    why = ("%s ⇒ 锚点达成率 %.3f；H 修正 ×%.3f、warps ×%.3f、vec ×%.3f、"
           "block_rows ×%.3f" % (REDUCE_ANCHOR[res["reduce_impl"]][2], base,
                                 h_eff, w_eff, v_eff, br_eff))
    return u, why
def analyze(M, H, block_rows=1, warps=4, vec_width=2, reduce_impl="shfl",
            dtype_bytes=2, outputs=2, peak_bw_gbs=PEAK_BW_GBS):
    res = _resources(H, block_rows, warps, vec_width, reduce_impl, dtype_bytes)
    errs = _legality(M, H, block_rows, warps, vec_width, outputs, reduce_impl, res)
    bytes_ = outputs * M * H * dtype_bytes
    t_memory_us = bytes_ / (peak_bw_gbs * 1e9) * 1e6
    grid = (M + block_rows - 1) // block_rows if block_rows > 0 else 0
    out = {
        "M": M, "H": H,
        "tile": {"block_rows": block_rows, "warps": warps,
                 "vec_width": vec_width, "reduce_impl": res["reduce_impl"]},
        "resources": res,
        "grid": grid,
        "bytes": bytes_,
        "flops": 0,
        "bound": "memory",
        "outputs": outputs,
        "t_memory_us": round(t_memory_us, 1),
        "t_floor_us": round(t_memory_us, 1),
        "model_limit": ("经验式，从 3 个同形状实测点（lightop 0.811 / tilelang 0.723 / "
                        "triton 0.660，M=8192 H=4096 bf16）反推。只建模归约方式、"
                        "归约深度、Vec 宽度与 LDS 占用；cache 行为、启动开销、"
                        "num_stages、寄存器压力全没建模。只在一个形状上验证过，"
                        "只能给量级，不能当预测即事实。"),
    }
    if errs:
        out["illegal"] = True
        out["reject_reason"] = errs
        out["confidence"] = "none"
        return out
    util, why = _predict_util(res, H, warps, vec_width, block_rows)
    out["predicted_util"] = round(util, 3)
    out["predicted_us"] = round(t_memory_us / util, 1) if util else None
    out["predicted_reason"] = why
    out["illegal"] = False
    if H == ANCHOR_H and vec_width in (2, 4) and warps in (2, 4, 8):
        out["confidence"] = "high"
    elif 1024 <= H <= 16384 and vec_width <= 4:
        out["confidence"] = "medium"
    else:
        out["confidence"] = "low"
    return out