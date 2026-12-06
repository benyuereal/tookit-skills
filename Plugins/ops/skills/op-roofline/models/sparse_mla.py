import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    LDS_BUDGET,
    VGPR_BUDGET,
    VGPR_BUDGET_NON_768,
    WAVE_SIZE,
    source_of,
)
CU_FALLBACK = CU_COUNT      # gfx938 实测，2026-11-13 由 69 更正为 64
CU_FALLBACK_SOURCE = "engine/constants.py:cu_count（%s）" % (
    source_of("cu_count") or "fallback")
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["s", "h", "topk", "d", "bm", "thr", "bi", "split"],
    "peak": "bf16",         # 分母用 constants.compute.bf16_gemm_peak_tf
    "bound": "mixed",
}
def _cu_count(device=None):
    try:
        import torch
        n = torch.cuda.get_device_properties(device).multi_processor_count
        if n:
            return int(n)
    except Exception:
        pass
    import sys
    print("caveat CU 数无法从设备读取，退回 %s = %d" % (CU_FALLBACK_SOURCE, CU_FALLBACK),
          file=sys.stderr)
    return CU_FALLBACK
MMA_PEAK_PER_CYCLE = 25.2   # constants.yaml:compute.mma_issue_peak
MMA_PEAK_SOURCE = "constants.yaml:compute.mma_issue_peak（由实测 279 TF @1350MHz 反解，2026-11-23）"
CU = _cu_count()
VF_LIMIT = VGPR_BUDGET
VF_LIMIT_NO768 = VGPR_BUDGET_NON_768
LDS_PER_CU = LDS_BUDGET
WAVE = WAVE_SIZE
def analyze(S, H, topk, d, bm, thr, bi, split, replicate_h=None,
            clock_ghz=1.15, bw_gbs=1634.0, nvalid=None, lds_bytes=None):
    nvalid = topk if nvalid is None else nvalid
    replicate_h = replicate_h if replicate_h is not None else (2 if H >= 64 else 4 if H >= 32 else 1)
    h_per_block = H // replicate_h
    blocks = -(-nvalid // bi)
    ctas = S * replicate_h * split          # split-K：把每 CTA 的块序列再切成 split 段
    flops = 4.0 * S * H * topk * d
    mmas = flops / 8192.0                                        # 每条 MFMA 8192 FLOP
    kv_bytes = S * replicate_h * blocks * bi * d * 2   # 读 KV 的总量；split 只切分不重读
    combine_bytes = (ctas * bm * d * 4 * 2) if split > 1 else 0
    mem_us = kv_bytes / (bw_gbs * 1e9) * 1e6
    mma_us = mmas / (MMA_PEAK_PER_CYCLE * clock_ghz * 1e9) * 1e6
    combine_us = combine_bytes / (bw_gbs * 1e9) * 1e6
    lds_used = 3 * bi * (d // 4) * 2 + bm * bi * 4
    lds_ratio = lds_used / LDS_PER_CU
    cta_by_vgpr = int(VF_LIMIT // (256.0 * thr))
    cta_by_lds = int(LDS_PER_CU // lds_used)
    cta_per_cu = max(1, min(cta_by_vgpr, cta_by_lds))
    waves = ctas * (thr // WAVE)
    waves_per_cu = waves / CU
    rounds = -(-ctas // (CU * int(cta_per_cu)))
    serial_chain = -(-blocks // split)
    block_slots_total = ctas * serial_chain
    per_block = {
        "mem_us": mem_us * CU / block_slots_total,
        "mma_us": mma_us * CU / block_slots_total,
        "slots_per_cu": block_slots_total / CU,
    }
    return {
        "blocks": blocks, "ctas": ctas, "mmas": mmas, "kv_mb": kv_bytes / 2**20,
        "bound": "compute" if mma_us > mem_us else "memory",
        "mem_us": mem_us, "mma_us": mma_us, "split": split,
        "combine_us": combine_us, "combine_mb": combine_bytes / 2**20,
        "per_block": per_block,
        "cta_per_cu": cta_per_cu, "rounds": rounds,
        "lds_kb": lds_used / 1024.0, "lds_ratio": lds_ratio,
        "lds_ok": lds_ratio <= 0.85,
        "waves_per_cu": waves_per_cu, "serial_chain": serial_chain,
        "h_per_block": h_per_block,
    }
def decompose(r, measured_us):
    """把实测摊到「每 CU 每块」，看它离「串行地板」和「重叠地板」各多远。"""
    pb = r["per_block"]
    m = measured_us * CU / (r["ctas"] * r["blocks"])
    serial = pb["mem_us"] + pb["mma_us"]
    overlap = max(pb["mem_us"], pb["mma_us"])
    return {
        "measured": m, "mem": pb["mem_us"], "mma": pb["mma_us"],
        "serial": serial, "overlap": overlap,
        "unexplained": m - serial,
        "vs_overlap": m / overlap,
    }
def verdict(r, measured_us=None):
    """给出绑定约束。判据：某地板到实测的占比。"""
    if measured_us is None:
        return "未给实测，只能说内存地板 %.0f µs / 算力地板 %.0f µs" % (r["mem_us"], r["mma_us"])
    m = measured_us
    d = decompose(r, m)
    pb = r["per_block"]
    out = []
    if not r["lds_ok"]:
        out.append("blocked **LDS 预算 %.0f KB = %.0f%% of 64 KB（R6）⇒ 本次数值预测作废。**"
                   % (r["lds_kb"], r["lds_ratio"] * 100))
        if r["lds_ratio"] > 1.0:
            out.append("   直接超限，编译期就该否掉，不需要上卡。")
        else:
            out.append("   剩余 %.0f KB 不足以再放任何 buffer，编译器会把东西挤进 VGPR/scratch，"
                       "并发与向量化会同时崩——此时「减少块数省固定开销」的账算不成立。"
                       % (64 - r["lds_kb"]))
        out.append("")
    out.append("每 CU 每块：内存 %.2f µs + 算力 %.2f µs ⇒ 串行地板 %.2f µs / 重叠地板 %.2f µs"
               % (d["mem"], d["mma"], d["serial"], d["overlap"]))
    out.append("实测每 CU 每块 %.2f µs  ⇒ 比重叠地板慢 %.1f×，比串行地板慢 %.1f×"
               % (d["measured"], d["vs_overlap"], d["measured"] / d["serial"]))
    if d["unexplained"] > 0.15 * d["serial"]:
        out.append("其中 **%.2f µs 连「内存+算力完全串行」都解释不了**（占实测 %.0f%%）——"
                   "这段是每块都有的固定延迟（屏障/归约/依赖等待），跟块大小无关。"
                   % (d["unexplained"], d["unexplained"] / d["measured"] * 100))
    if r["cta_per_cu"] <= 1.0:
        out.append("每 CU 只驻 %.1f 个 CTA ⇒ 等待期间没有别的 CTA 可调度（R3）。"
                   % r["cta_per_cu"])
    out.append("")
    out.append("⇒ 可达上界：把内存与算力完全重叠 = %.0f µs（现 %.0f µs，%.1f× 空间）"
               % (d["overlap"] * pb["slots_per_cu"], m, m / (d["overlap"] * pb["slots_per_cu"])))
    out.append("⇒ 绑定约束：**依赖链/并发**，不是吞吐。要动的是"
               "「每块固定开销」与「同时在飞的独立依赖链数」，不是继续抠指令数。")
    return "\n".join(out)