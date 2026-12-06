import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    LDS_BUDGET,
    VGPR_BUDGET,
    WAVE_SIZE,
    bw_peak_gbs,
)
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["m", "n", "k", "bm", "bn", "bk", "warps", "stages", "split_k"],
    "peak": "bf16",
    "bound": "compute",
}
PEAK_BW_GBS = bw_peak_gbs("rw_2to1")   # bw-ladder 2_rw_2to1（GEMM 是 2 读 1 写）
PEAK_TF_BF16 = 279.0            # constants.yaml compute.bf16_gemm_peak_tf（achievable）
MFMA_FLOPS = 8192               # 16x16x16 bf16
UTIL_CEILING = 0.96             # 极好实现能达到 ISA floor 的 96%（hbird 实测）
UTIL_TYPICAL = 0.80             # 常规已调优实现（hipBLASLt 的 82-85% 的中位）
UTIL_FLOOR = 0.55               # 驻留不足时的下限（低于此说明 tile 选坏了）
def _resources(bm, bn, bk, warps, stages, dtype_bytes, b_via_vgpr=True,
               lds_rows=None):
    rows = lds_rows if lds_rows else bm
    """资源用量。
    **LDS 公式的关键修正（2026-11-24，被 hbird 实测推翻过一次）**
    我第一版写 `(BM*BK + BK*BN) * dtype * stages`，对 256×256×64 双缓冲
    算出 131072 B —— 但 hbird 的同 tile 实测 LDS 只要 **32768 B per CTA**
    （64 KB/CU 装 2 个 CTA，16 waves/CU）。
    根因：**B 不走 LDS，直接进 VGPR**（hbird DESIGN.md Phase 1：
    "A staged through LDS, B straight to VGPR"）。
    走 LDS 的只有 A：`BM*BK*dtype*stages` = 256*64*2*2 = 65536 B…
    仍不等于 32768。再查：实际是 **2 × 16 KB（BK=64）**，即单 stage 只 16 KB —
    说明 A 也是按 32-row 子块分步搬的（Phase 2：32-row sub-quarter, 3 buffers）。
    ⇒ 真实 LDS 取决于**设计**，不是单纯 tile 尺寸。
    本模型只能给**上界**（A+B 都过 LDS 的最坏情况），并在输出里标明；
    若调用方知道该实现 B 不走 LDS，传 `b_via_vgpr=True`（默认）只算 A。
    这也是 `model_limit` 必须存在的原因：**同一个 tile 不同设计，LDS 差 4 倍。**
    """
    if b_via_vgpr:
        lds = rows * bk * dtype_bytes * stages
    else:
        lds = (rows * bk + bk * bn) * dtype_bytes * stages   # A+B 都走 LDS（上界）
    threads = warps * WAVE_SIZE
    acc = (bm * bn) // threads if threads else 0
    vgpr = acc + 64
    by_vgpr = VGPR_BUDGET // (vgpr * threads) if vgpr * threads else 0
    by_lds = LDS_BUDGET // lds if lds else 0
    ctas = min(x for x in (by_vgpr, by_lds) if x > 0) if (by_vgpr or by_lds) else 0
    waves_per_cta = max(1, threads // WAVE_SIZE)
    return {"lds": lds, "vgpr": vgpr, "threads": threads,
            "ctas_per_cu": ctas, "waves_per_cta": waves_per_cta,
            "cta_per_cu_vgpr": by_vgpr, "cta_per_cu_lds": by_lds}
def _legality(m, n, k, bm, bn, bk, split_k, res):
    """硬约束。任一条不过 → illegal，并给出具体数字。"""
    errs = []
    if res["lds"] > LDS_BUDGET:
        errs.append("LDS=%d B > %d（BM=%d BN=%d BK=%d stages=%d）"
                    % (res["lds"], LDS_BUDGET, bm, bn, bk, res["stages"] if "stages" in res else 0))
    if res["vgpr"] > 255:
        errs.append("VGPR≈%d > 255（累加器 %d + 开销 64）" % (res["vgpr"], res["vgpr"] - 64))
    if k % bk != 0:
        errs.append("K=%d 不能被 BK=%d 整除（会引入 padding）" % (k, bk))
    if bk % 16 != 0:
        errs.append("BK=%d 不是 MFMA k 步长 16 的倍数" % bk)
    grid = _grid(m, n, bm, bn)
    if grid < CU_COUNT:
        errs.append("grid=%d < CU 数 %d（填不满，延迟藏不住）" % (grid, CU_COUNT))
    return errs, grid
def _grid(m, n, bm, bn):
    return ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
def _predict_util(res, grid, bm, bn):
    if res["ctas_per_cu"] <= 0:
        return 0.0, "驻留 0 CTA/CU —— 跑不起来"
    c = res["ctas_per_cu"]
    area = bm * bn
    grid_deficit = max(0.0, 1.0 - grid / (CU_COUNT * 4))
    if c == 1 and area <= 128 * 128:
        u = UTIL_FLOOR + 0.10 * (1.0 - grid_deficit)
        why = "驻留 1 CTA/CU 且 tile ≤128×128 ⇒ 延迟藏不住（档位：下限）"
        if grid_deficit > 0:
            why += "；grid 缺口 %.0f%%，split_k 有用" % (grid_deficit * 100)
        return u, why
    if c >= 2 and area < 256 * 256:
        u = (UTIL_TYPICAL - 0.05) + 0.05 * min(1.0, (c - 2) / 2.0)
        return u, "驻留 %d CTA/CU ⇒ 常规已调优区间 %.0f%%~%.0f%%" % (
            c, (UTIL_TYPICAL - 0.05) * 100, UTIL_TYPICAL * 100)
    if area >= 256 * 256 and c >= 1:
        u = UTIL_TYPICAL + (UTIL_CEILING - UTIL_TYPICAL) * min(1.0, (c) / 2.0)
        return u, "tile ≥256×256 且驻留 %d ⇒ 有机会摸 ISA floor 的 %.0f%%" % (
            c, UTIL_CEILING * 100)
    return UTIL_TYPICAL, "未命中任何档位，取常规中位"
def analyze(m, n, k, bm=128, bn=128, bk=64, warps=8, stages=3, split_k=1,
            dtype_bytes=2, b_via_vgpr=True, lds_sub_rows=None):
    """返回资源、地板、预测。**illegal 配置给 reject_reason，不硬算。**"""
    res = _resources(bm, bn, bk, warps, stages, dtype_bytes, b_via_vgpr,
                     lds_rows=lds_sub_rows)
    res["lds_is_upper_bound"] = lds_sub_rows is None
    res["lds_note"] = ("A 按整块 %d 行算（上界）；实际实现若分块搬，LDS 会更小。"
                       "hbird 实测 256×256×64 用 32KB/CTA，本式给 64KB。"
                       % bm) if lds_sub_rows is None else ("A 按 %d 行子块算" % lds_sub_rows)
    res["stages"] = stages
    errs, grid = _legality(m, n, k, bm, bn, bk, split_k, res)
    grid *= split_k          # split_k 把 K 维切分，并行块数随之增加
    flops = 2 * m * n * k
    bytes_ = (m * k + k * n + m * n) * dtype_bytes
    t_compute_us = flops / (PEAK_TF_BF16 * 1e12) * 1e6
    t_memory_us = bytes_ / (PEAK_BW_GBS * 1e9) * 1e6
    t_floor_us = max(t_compute_us, t_memory_us)
    ai = flops / bytes_ if bytes_ else 0
    out = {
        "m": m, "n": n, "k": k,
        "tile": {"bm": bm, "bn": bn, "bk": bk, "warps": warps,
                 "stages": stages, "split_k": split_k},
        "resources": res, "grid": grid,
        "flops": flops, "bytes": bytes_, "ai": round(ai, 1),
        "bound": "compute" if t_compute_us >= t_memory_us else "memory",
        "t_compute_us": round(t_compute_us, 1),
        "t_memory_us": round(t_memory_us, 1),
        "t_floor_us": round(t_floor_us, 1),
        "model_limit": ("经验式，从 3 个实测点（hbird ISA floor 686.5 TF / "
                        "我们结构 658.1 / hipBLASLt 581）反推。只建模 tile 装得下与"
                        "驻留够不够；epilogue 隐藏、A 读阻塞、barrier 摊薄全没建模。"
                        "只能给量级，不能当预测即事实。"),
    }
    if errs:
        out["illegal"] = True
        out["reject_reason"] = errs
        out["confidence"] = "none"
        return out
    util, why = _predict_util(res, grid, bm, bn)
    grid_need = CU_COUNT * 4          # 4 波才谈得上充分并行
    if grid < grid_need:
        deficit = 1.0 - grid / grid_need
        util = util * (1.0 - 0.5 * deficit)   # 最多打对折
        why += "；grid=%d < %d，并行度缺口 %.0f%% ⇒ util ×%.2f" % (
            grid, grid_need, deficit * 100, 1.0 - 0.5 * deficit)
    out["predicted_mfu"] = round(util, 3)
    out["predicted_us"] = round(t_floor_us / util, 1) if util else None
    out["predicted_reason"] = why
    big = bm * bn >= 256 * 256
    out["confidence"] = "medium" if big else "low"
    out["illegal"] = False
    return out