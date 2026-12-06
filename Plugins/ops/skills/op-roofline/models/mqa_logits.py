import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import CU_COUNT as CU_FALLBACK, source_of  # noqa: E402
CU_FALLBACK_SOURCE = "engine/constants.py:cu_count（%s）" % (
    source_of("cu_count") or "fallback")
MODEL_SPEC = {
    "fn": "analyze",
    "args": ["s", "h", "skv", "d"],
    "peak": "fp8",          # 分母用 constants.fp8_peak_layers.achievable_tf
    "legacy": "mqa-logits", # 保留原有打印格式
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
CU = _cu_count()
def analyze(S, H, SKV, D, BM=128, BN=128, kv_bytes=2, q_bytes=2,
            peak_tf=579.7, bw_gbs=1634.0, fuse_topk=False,
            q_per_ktile=1, next_n=1, fold_nextn=False):
    if S <= 0 or H <= 0 or SKV <= 0 or D <= 0:
        raise SystemExit("S/H/SKV/D 必须为正")
    if fold_nextn:
        if next_n <= 0:
            raise SystemExit("fold_nextn=True 时 next_n 必须 >= 1")
        if S % next_n:
            raise SystemExit("fold_nextn 要求 S(%d) 能被 next_n(%d) 整除" % (S, next_n))
        if q_per_ktile == 1:                    # 未显式指定时才由 fold 推导
            q_per_ktile = next_n
    if q_per_ktile <= 0:
        raise SystemExit("q_per_ktile 必须 >= 1")
    flops = 2.0 * S * H * SKV * D
    mma = flops / 8192.0                      # 按 16x16x16 计条数（形状效率另说）
    k_passes = -(-S // q_per_ktile)
    k_read = SKV * D * kv_bytes * k_passes
    q_read = S * H * D * q_bytes
    out = (S * SKV * 4) if not fuse_topk else (S * 64 * 4)
    mem_bytes = k_read + q_read + out
    mem_us = mem_bytes / (bw_gbs * 1e9) * 1e6
    comp_us = flops / (peak_tf * 1e12) * 1e6
    ai = flops / max(k_read, 1)
    return {
        "flops_tf_equiv": flops / 1e9, "mma": mma,
        "q_per_ktile": q_per_ktile, "k_passes": k_passes,
        "next_n": next_n, "fold_nextn": fold_nextn,
        "k_mb": k_read / 2**20, "q_mb": q_read / 2**20, "out_mb": out / 2**20,
        "mem_mb": mem_bytes / 2**20, "mem_us": mem_us, "comp_us": comp_us,
        "ai": ai,
        "balance_ai": peak_tf * 1e12 / (bw_gbs * 1e9),   # 机器平衡点
        "bound": "compute" if comp_us > mem_us else "memory",
        "peak_tf": peak_tf, "D": D,
    }
def verdict(r, measured_us=None):
    out = []
    out.append("复用 q_per_ktile=%d（机器平衡点 %.0f FLOP/B）"
               % (r["q_per_ktile"], r["balance_ai"]))
    out.append("算术强度 %.0f FLOP/B ⇒ 结构性**%s受限**"
               % (r["ai"], "算力" if r["bound"] == "compute" else "访存"))
    out.append("  K 流式读 %d 遍 ⇒ 读 K %.1f MB + 写 logits %.1f MB + 读 Q %.1f MB "
               "= %.1f MB ⇒ 内存地板 %.1f µs"
               % (r["k_passes"], r["k_mb"], r["out_mb"], r["q_mb"],
                  r["mem_mb"], r["mem_us"]))
    out.append("  %.1f GFLOP / 峰值 %.0f TF ⇒ 算力地板 %.1f µs"
               % (r["flops_tf_equiv"], r["peak_tf"], r["comp_us"]))
    if r["q_per_ktile"] == 1:
        out.append("  caveat q_per_ktile=1 = 现成 decode 内核：只把 heads 并进 GEMM 的 N 维，"
                   "query 之间完全不复用 K。")
        out.append("    把 next_n（或跨 query）并进 N 维可令 K 读量降到 1/N —— "
                   "这是**重构数据流**，不是调 tile 参数。")
    if r["out_mb"] > r["k_mb"]:
        out.append("  caveat logits 输出(%.1f MB) **大于** K 读入(%.1f MB) ⇒ 不融合 topk 就是在搬运比输入更大的中间量"
                   % (r["out_mb"], r["k_mb"]))
    if r["D"] <= 256:
        out.append("  caveat 峰值 %.0f TF 是在 **K 很大** 的 dense GEMM 上标定的；本算子 K=D=%d 只有 %d 步，"
                   "能否达到该峰值**未验证**——这是本模型最大的不确定项。"
                   % (r["peak_tf"], r["D"], -(-r["D"] // 32)))
        out.append("     要先做一个「同形状、只跑 QK、无 ReLU/无输出」的微基准，把该形状的实际 MMA 峰值钉住，"
                   "否则所有达成率都是拿错的尺子量。")
    if measured_us:
        m = measured_us
        tf = r["flops_tf_equiv"] * 1e9 / (m * 1e-6) / 1e12
        out.append("")
        out.append("实测 %.1f µs ⇒ %.1f TF = 峰值的 %.0f%%；内存地板占实测 %.0f%%"
                   % (m, tf, tf / r["peak_tf"] * 100, r["mem_us"] / m * 100))
        if r["mem_us"] / m < 0.5:
            out.append("⇒ 实测比内存地板高 %.1f×，DRAM 只占 %.0f%% ⇒ 瓶颈**不在 DRAM**。"
                       % (m / r["mem_us"], r["mem_us"] / m * 100))
            out.append("   与「结构性访存受限」不矛盾：多读的那 %d 份被 L2 吸收了"
                       "（kb §四 实测 TCC_HIT 89%%）。" % (r["k_passes"] - 1))
            out.append("   ⇒ 瓶颈在**片上**（L2→CU 搬运、MMA 发射、同步）。"
                       "杠杆仍是减少重复搬运（fold/提高 q_per_ktile），而不是提高 DRAM 带宽。")
        else:
            out.append("⇒ 绑定约束：**访存**（K 被读 %d 遍，内存地板已占实测 %.0f%%）。"
                       % (r["k_passes"], r["mem_us"] / m * 100))
            out.append("   先查 next_n 折叠与跨 query 复用，别去调 tile 参数。")
    return "\n".join(out)