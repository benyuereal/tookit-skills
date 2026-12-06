import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    VGPR_BUDGET,
    bw_peak_gbs,
)
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["M", "H", "reads", "dtype_bytes", "impl"],
    "shape_args": ["M", "H"],
    "peak": "bf16",
    "bound": "memory",
}
PEAK_BW_GBS = bw_peak_gbs("rw_2to1")   # contract.floor.peak（与其它模型同一分母）
BLOCK = 256                      # 每 CTA 线程数（triton 默认展开后的实际值）
ELEMS_PER_THREAD = 8             # 每线程处理 8 个元素（BLOCK=8192 那档）
ANCHOR_H = 4096
ANCHOR_DTYPE_BYTES = 2        # bf16
LAUNCH_US = 54.08             # 空 kernel 同 grid(4096) 实测
RAMP_US = 36.82               # 截距 90.9 - 空 kernel
FIXED_US = LAUNCH_US + RAMP_US
ANCHOR_MARGINAL_GBS = 1460.0
SPLIT_PENALTY_US_PER_PASS = 48.25   # 96.5 / 2 趟
H_EXP = 0.05
READS_EXP = 0.10
UTIL_CEILING = 0.95
def _canon_impl(impl):
    s = str(impl or "").strip().lower()
    return {"triton": "triton", "hip": "hip", "torch": "torch",
            "tilelang": "tilelang"}.get(s, s or "unknown")
def _model_limit():
    return ("只在 triton + H=4096 + bf16 + M=4096/8192/16384 上验证；"
            "H 变化靠小幅指数外推，未在其它 H 复测。固定项拆分依赖"
            "空 kernel 与同一 grid，换 grid 形状需重测。")
def analyze(M, H, reads=2, dtype_bytes=2, impl="triton", **kw):
    """返回该形状的预测：固定项、边际项、预测耗时与两条判据。"""
    M = int(M)
    H = int(H)
    reads = int(reads)
    dtype_bytes = int(dtype_bytes)
    passes = reads + 1                       # 读 + 写
    bytes_total = M * H * passes * dtype_bytes
    marginal_us = bytes_total / (ANCHOR_MARGINAL_GBS * 1e3)
    if H != ANCHOR_H and ANCHOR_H > 0:
        marginal_us *= (float(ANCHOR_H) / H) ** H_EXP
    fixed_us = FIXED_US
    if reads != 2:
        fixed_us *= 1.0 + 0.05 * (reads - 2)
    total_us = fixed_us + marginal_us
    fixed_share = fixed_us / total_us if total_us > 0 else 0.0
    achieved_gbs = bytes_total / total_us / 1e3 if total_us > 0 else 0.0
    util = min(UTIL_CEILING, achieved_gbs / PEAK_BW_GBS)
    if fixed_share >= 0.25:
        verdict = "fixed-cost-bound"
        advice = ("固定开销占 %.0f%%（%.1f us），先把 launch/斜坡压下去；"
                  "此时调访存宽度几乎不动总时间" % (fixed_share * 100, fixed_us))
    elif util >= 0.85:
        verdict = "bandwidth-bound"
        advice = "已达 %.0f%% 峰值带宽，访存微调到顶；要再快只能减少字节（融合）" % (util * 100)
    else:
        verdict = "memory-bound"
        advice = ("边际带宽 %.0f GB/s 对峰值 %.0f（%.0f%%），还有余量"
                  % (ANCHOR_MARGINAL_GBS, PEAK_BW_GBS, util * 100))
    threads_per_elem = 1                 # 每线程 8 个元素 → 见 BLOCK 与 vec
    elems = M * H
    threads = (elems + ELEMS_PER_THREAD - 1) // ELEMS_PER_THREAD
    launch_ctas = (threads + BLOCK - 1) // BLOCK
    waves = round(launch_ctas / float(CU_COUNT), 2)
    vgpr_per_thread = 40
    by_vgpr = VGPR_BUDGET // (vgpr_per_thread * BLOCK) if BLOCK else 0
    by_threads = 2048 // BLOCK if BLOCK else 0
    resident = max(1, min(x for x in (by_vgpr, by_threads) if x > 0))
    return {
        "op": "elementwise",
        "shape": {"M": M, "H": H, "reads": reads, "dtype_bytes": dtype_bytes},
        "impl": _canon_impl(impl),
        "predicted_us": round(total_us, 2),
        "fixed_us": round(fixed_us, 2),
        "fixed_share": round(fixed_share, 4),
        "launch_us": LAUNCH_US,
        "ramp_us": RAMP_US,
        "marginal_us": round(marginal_us, 2),
        "bytes_total": bytes_total,
        "achieved_gbs": round(achieved_gbs, 1),
        "marginal_gbs": ANCHOR_MARGINAL_GBS,
        "peak_gbs": PEAK_BW_GBS,
        "util": round(util, 4),
        "bound": "memory",
        "verdict": verdict,
        "advice": advice,
        "grid": int(launch_ctas),
        "waves_per_cu": waves,
        "cta_per_cu": resident,          # 每 CU 同时驻留几个 CTA（资源算式）
        "resources": {"ctas_per_cu": resident,
                      "vgpr_per_thread": vgpr_per_thread,
                      "by_vgpr": by_vgpr, "by_threads": by_threads},
        "model_limit": _model_limit(),
    }