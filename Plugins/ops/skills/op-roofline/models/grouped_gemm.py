import sys as _sys
from pathlib import Path as _Path
_ENGINE = _Path(__file__).resolve().parents[3] / "engine"
if str(_ENGINE) not in _sys.path:
    _sys.path.insert(0, str(_ENGINE))
from constants import (  # noqa: E402
    CU_COUNT,
    LDS_BUDGET,
    VGPR_PER_CU,
    WAVE_SIZE,
    bw_peak_gbs,
    source_of,
)
MODEL_SPEC = {
    "fn": "derive_grouped_gemm",
    "args": ["E", "H", "I", "M", "TOPK", "route_counts", "tile", "cu_count",
             "achievable_tf", "measured_us"],
    "peak": None,
    "bound": "mixed",
}
CU_FALLBACK = CU_COUNT
CU_FALLBACK_SOURCE = "engine/constants.py:cu_count（%s）" % (
    source_of("cu_count") or "fallback")
LDS_PER_CU = LDS_BUDGET              # B，gfx938 每 CU 64 KB
BF16_BYTES = 2
MFMA_FLOPS = 8192                   # 16×16×16 bf16 一条 = 8192 FLOP
LARGE_SHAPE_ACHIEVABLE_TF = 279.0
PAD_CALIBER_ALIGN = 64
OCCUPANCY_RATIO_1_CTA = 90.0 / 213.9
PEAK_READ_GBS = bw_peak_gbs("read_only")    # bw-ladder 2_read_only（纯读实测，sclk 1350）
PEAK_WRITE_GBS = bw_peak_gbs("write_only")  # bw-ladder 2_write_only（纯写实测）
DDR_GRANULE_B = 128        # constants.yaml:memory.ddr_access_granule（miss 项 × 128 B）
GAP_AXES = ("compute", "memory", "latency")
GAP_AXIS_DOC = {
    "compute": "1 − achieved_tf/achievable_tf：算力轴上**未达成**的比例（分母=同形状实测可达）",
    "memory": "1 − 内存地板/实测（带宽口径）：内存轴上还有多少比例不是访存撑住的",
    "latency": "有分母的 stall fraction（仅 PMC 实测可给）：等待占比，模型自己不算",
}
_STRUCTURAL_BINDINGS = ("compute", "grid_quantization", "padding", "unknown")
assert "gather" not in _STRUCTURAL_BINDINGS, \
    "gather 只能来自 a_layout_probe 对照实测，不许进结构性判据（discipline ③）"
_LAYERS = ("necessary_work", "interface_split", "implementation", "measured")
assert len(set(_LAYERS)) == 4
LAYER_ACTIONS = {
    "necessary_work": ["change_algorithm"],          # 算法必要工作量：只能换算法
    "interface_split": ["fuse_kernels", "regrid"],   # 当前拆分/接口：融合 / 重排 grid
    "implementation": ["rewrite_impl"],              # 实现多做工作：改实现
    "measured": [],                                  # 纯实测未归类：先补证据
}
DEFAULT_NOT_ACCOUNTED = ["lds_conflict", "issue_stall"]
NOT_ACCOUNTED_DOC = {
    "lds_conflict": "LDS bank conflict / swizzle 代价未建模（tile 改 layout 才能影响，本模型只算容量）",
    "issue_stall": "非 MMA 指令发射与等待（地址计算、掩码、屏障、依赖链）未建模",
}
def _cu_count(device=None):
    """从设备查询 CU 数；读不到时退回 constants.yaml 的实测值并打印来源。"""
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
def _ceil_div(a, b):
    return -(-int(a) // int(b))
def _norm_tile(tile):
    """tile 的键大小写都收（BM/bm 都行），返回统一大写的 dict。"""
    if not isinstance(tile, dict):
        raise SystemExit("tile 必须是 dict，形如 {'BM':128,'BN':128,'BK':64,'warps':8,'stages':2}")
    low = {str(k).lower(): v for k, v in tile.items()}
    out = {}
    for k in ("BM", "BN", "BK", "warps", "stages"):
        if k.lower() not in low:
            raise SystemExit("tile 缺 %s（现有键：%s）" % (k, sorted(low)))
        out[k] = int(low[k.lower()])
    return out
def _norm_counts(route_counts, E, nslot):
    """路由直方图归一化；缺省用均匀路由（并标注这是假设，不是实测）。"""
    warnings = []
    if route_counts is None:
        base = nslot // E
        counts = [base] * E
        counts[0] += nslot - sum(counts)
        warnings.append("route_counts 未给：按**均匀路由**假设 %s；真实路由的 padding 只会更高"
                        % (counts,))
        return counts, warnings
    counts = [int(c) for c in route_counts]
    if len(counts) != E:
        raise SystemExit("route_counts 长度 %d ≠ E=%d" % (len(counts), E))
    if any(c < 0 for c in counts):
        raise SystemExit("route_counts 有负数：%s" % (counts,))
    if sum(counts) != nslot:
        warnings.append("route_counts 和 = %d ≠ nslot = %d（路由与形状不一致，"
                        "padding 用给定直方图算，但结论要打折）" % (sum(counts), nslot))
    return counts, warnings
def _row_padding(counts, align):
    n = sum(counts)
    executed = sum(_ceil_div(c, align) * align for c in counts)
    waste = (executed / float(n) - 1.0) if n else None
    return executed, waste
def _launch_geometry(tile, nslot, E, n_n_tiles):
    BM, BK, BN = tile["BM"], tile["BK"], tile["BN"]
    block_slots = _ceil_div(nslot, BM) + E
    lds = (BM * BK + BK * BN) * BF16_BYTES * tile["stages"]
    resident = (LDS_PER_CU // lds) if 0 < lds <= LDS_PER_CU else 0
    launch_ctas = block_slots * n_n_tiles
    return {
        "block_slots": block_slots,
        "n_n_tiles": n_n_tiles,
        "launch_ctas": launch_ctas,
        "lds_per_cta_bytes": lds,
        "lds_per_cta_kb": round(lds / 1024.0, 1),
        "resident_cta_per_cu": resident,
    }
def _floors(flops, achievable_tf, measured_us, executed_rows, necessary_rows,
            launch_ctas, launch_cta_per_cu, cu_count, occupancy_ceiling_tf):
    compute_us = flops / (achievable_tf * 1e12) * 1e6
    pad_ratio = (executed_rows / float(necessary_rows)) if necessary_rows else 1.0
    padding_us = compute_us * pad_ratio
    engaged = max(1, min(launch_ctas, cu_count))
    grid_us = padding_us * (cu_count / float(engaged))
    occ_us = (flops / (occupancy_ceiling_tf * 1e12) * 1e6
              if occupancy_ceiling_tf else None)
    cands = [x for x in (compute_us, padding_us, grid_us, occ_us) if x is not None]
    resid = measured_us - max(cands)
    return {
        "compute_floor_us": round(compute_us, 2),
        "padding_floor_us": round(padding_us, 2),
        "grid_floor_us": round(grid_us, 2),
        "occupancy_floor_us": round(occ_us, 2) if occ_us is not None else None,
        "measured_us": round(measured_us, 2),
        "residual": round(resid, 2),
        "residual_ratio": round(resid / measured_us, 3) if measured_us else None,
        "grid_floor_note": ("grid_floor 按**真实 launch**（launch_ctas=%d，launch_cta_per_cu=%.3f）；"
                            "block 维 ctas 只作对账" % (launch_ctas, launch_cta_per_cu)),
        "occupancy_floor_note": ("occupancy_floor = flops / 占空上限（1 CTA/CU 经验锚点约 90 TF）；"
                                 "它与实测贴合说明 binding=occupancy 自洽"),
    }
def _tile_flatness(tile_sweep, measured_us, launch_ctas, cu_count):
    if tile_sweep:
        rows = []
        for r in tile_sweep:
            try:
                rows.append((float(r["measured_us"]), str(r.get("cfg", r.get("tile", "?")))))
            except (KeyError, TypeError, ValueError):
                continue
        if len(rows) >= 2:
            cur = float(measured_us) if measured_us else max(v for v, _ in rows)
            best_us, best_cfg = min(rows, key=lambda x: x[0])
            gain = (cur - best_us) / cur if cur else 0.0
            lo, hi = min(v for v, _ in rows), max(v for v, _ in rows)
            spread = (hi / lo - 1.0) if lo else None
            flat = gain <= 0.10
            basis = ("tile_sweep：最好 %.2f µs vs 当前 %.2f µs = %+.1f%%（%d 组，"
                     "极差 %.1f%%）⇒ %s"
                     % (best_us, cur, -gain * 100, len(rows),
                        (spread or 0) * 100, "tile 全平" if flat else "tile 有杠杆"))
            return flat, basis, best_cfg, spread
    if launch_ctas < cu_count:
        return True, ("真实 launch = %d CTA < CU %d ⇒ 换 tile 不改变可驻留 CTA 数，"
                      "结构性推断 tile 全平（无扫描证据）" % (launch_ctas, cu_count)), None, None
    return None, ("无 tile 扫描证据，且 launch（%d CTA）≥ CU，无法判断 tile 是否全平 —— "
                  "不硬猜" % launch_ctas), None, None
def _occupancy_ceiling_tf(resident_cta_per_cu, achievable_tf):
    if not resident_cta_per_cu or resident_cta_per_cu <= 0 or not achievable_tf:
        return None
    if float(resident_cta_per_cu) >= 2.0:
        return None
    return achievable_tf * OCCUPANCY_RATIO_1_CTA
def _ceiling(achievable_tf, cta_per_cu, resident_cta_per_cu, achieved_tf):
    if not achievable_tf:
        return {"kind": "cta_per_cu_bound", "max_tf_at_current_grid": None,
                "formula": "min(achievable_tf × min(cta_per_cu, 1.0), "
                           "occupancy_ceiling_tf(resident_cta_per_cu))",
                "measured_tf": achieved_tf, "residual_pct": None,
                "upgrade_path": "缺 achievable_tf 分母，不发布上限"}
    grid_bound = achievable_tf * min(float(cta_per_cu), 1.0)
    occ_bound = _occupancy_ceiling_tf(resident_cta_per_cu, achievable_tf)
    cands = [x for x in (grid_bound, occ_bound) if x is not None]
    max_tf = min(cands) if cands else None
    residual = None
    if max_tf and achieved_tf:
        residual = (achieved_tf - max_tf) / max_tf * 100.0
    up = ("resident 1→2 CTA/CU（LDS 64KB→≤32KB）理论上可到 ~180 TF"
          "（**未实测**：2 CTA/CU 档没有本形状实测，仅方向估计，不许当结论；"
          "BK32/LDS32KB 的变体实测反而慢 2.2%，说明只降 LDS 不够）")
    return {
        "kind": "cta_per_cu_bound",
        "max_tf_at_current_grid": round(max_tf, 1) if max_tf is not None else None,
        "formula": "min(achievable_tf × min(cta_per_cu, 1.0), "
                   "occupancy_ceiling_tf(resident_cta_per_cu))",
        "grid_bound_formula": "achievable_tf × min(cta_per_cu, 1.0)",
        "grid_bound_basis": ("cta_per_cu = ctas_block_dim / CU（block 维打包上界）；"
                             "**不是 launch grid 上界** —— launch_ctas 已 ≥ CU，grid 不是短板"),
        "grid_bound_tf": round(grid_bound, 1),
        "occupancy_bound_tf": round(occ_bound, 1) if occ_bound is not None else None,
        "measured_tf": round(achieved_tf, 2) if achieved_tf is not None else None,
        "residual_pct": round(residual, 1) if residual is not None else None,
        "upgrade_path": up,
        "note": ("occupancy 上限来自「1 CTA/CU 时 ALU/MFMA 占空比约 42%%」这个**实测经验锚点**，"
                 "不是从 cta_per_cu 算出来的；2 CTA/CU 档本形状**无实测** ⇒ 不发布上限、"
                 "不线性外推。换 tile/换卡必须重测锚点"),
    }
def _binding(measured_us, compute_floor_us, launch_ctas, launch_cta_per_cu,
             resident_ctas_per_cu, cu_count, ctas_block_dim, padding_waste_block,
             denom_issue):
    if denom_issue:
        return "unknown", "分母不可用：%s" % denom_issue
    if measured_us is None or measured_us <= 0:
        return "unknown", "缺 measured_us（没有实测就没有绑定约束）"
    if measured_us <= compute_floor_us * 1.3:
        return "compute", ("measured %.2f µs ≤ compute_floor %.2f µs × 1.3 ⇒ 已贴同形状可达"
                           "算力地板（分母=同形状实测可达）" % (measured_us, compute_floor_us))
    if launch_ctas >= cu_count and resident_ctas_per_cu < 2:
        return "occupancy", (
            "launch_ctas=%d ≥ CU=%d（grid 够，不是网格量化的锅），但 resident=%.2f CTA/CU < 2"
            "（1 CTA/CU 的占空锚点约 90 TF = achievable 的 42%%）⇒ 每 CU 只有 1 个 CTA 在飞，"
            "8 个 wave 的延迟掩盖不足，属 occupancy 受限"
            % (launch_ctas, cu_count, resident_ctas_per_cu))
    if launch_ctas < cu_count:
        return "grid_quantization", (
            "launch_ctas=%d < CU=%d ⇒ 真实 launch 填不满机器（grid 量化，靠重排 grid / 融合修）"
            % (launch_ctas, cu_count))
    if padding_waste_block is not None and padding_waste_block > 0.10:
        return "padding", ("padding_waste_block=%.1f%% > 10%% ⇒ 按专家切块的尾部浪费是主因"
                           % (padding_waste_block * 100))
    return "unknown", "compute / occupancy / grid / padding 四条结构性判据都不成立，差距归未建模项"
def _bound_of(binding):
    if binding == "compute":
        return "compute"
    return "mixed"
def _layer_of(binding, measured_us, compute_floor_us, ctas_block_dim, cu_count,
              launch_ctas, resident_ctas_per_cu, tile_flat, tile_is_lever, tile_basis):
    if measured_us is None or not compute_floor_us:
        return "measured", "分母或实测缺失，无法归类：先补证据（%s）" % (tile_basis or "")
    if measured_us <= compute_floor_us * 1.3:
        return "necessary_work", (
            "measured %.2f µs ≈ compute_floor %.2f µs（≤1.3×）⇒ 剩下的是**算法必要工作量**"
            "（同样 FLOPs，换 tile / 改实现都到不了更低；只能换算法）"
            % (measured_us, compute_floor_us))
    if launch_ctas >= cu_count and resident_ctas_per_cu < 2:
        return "implementation", (
            "launch %d CTA ≥ %d CU（grid 够），但 resident=%.2f CTA/CU —— "
            "128×128×BK64×2stage 的 LDS 64KB 把驻留卡在 1，延迟掩盖不足 ⇒ 这是**当前实现**"
            "（资源配比）的问题，不是拆分/接口：改实现（降 LDS 抬驻留 / 换流水），"
            "不是重排 grid。%s"
            % (launch_ctas, cu_count, resident_ctas_per_cu, tile_basis or ""))
    if launch_ctas < cu_count and tile_flat:
        return "interface_split", (
            "真实 launch 只有 %d CTA < %d CU，且换 tile 不改变可驻留 CTA 数（%s）⇒ "
            "机器先被网格钉住，属拆分/接口交接：融合 / 重排 grid。"
            % (launch_ctas, cu_count, tile_basis or ""))
    if launch_ctas < cu_count:
        return "interface_split", (
            "真实 launch %d CTA < %d CU ⇒ 网格不够（拆分/接口层）；%s"
            % (launch_ctas, cu_count, tile_basis or ""))
    if tile_is_lever:
        return "implementation", (
            "tile 扫描显示还有 >10%% 可挖（%s）⇒ 当前实现的问题：先改实现，别换算法/拆分"
            % tile_basis)
    if binding == "padding":
        return "interface_split", (
            "binding=padding（按专家切块的尾部浪费）属于拆分/接口层；%s" % tile_basis)
    if binding == "gather":
        return "implementation", (
            "对照实测显示间接 A 明显更慢 ⇒ 当前实现的 gather 数据通路问题，改实现")
    return "measured", ("四条判据都不成立（launch_ctas=%d, resident=%.2f）—— 未归类，"
                        "先补证据（%s）"
                        % (launch_ctas, resident_ctas_per_cu, tile_basis or ""))
def _pmc_counter(pmc, name):
    if not isinstance(pmc, dict):
        return None
    counters = pmc.get("counters") or pmc.get("metrics") or {}
    item = counters.get(name)
    if item is None:
        return None
    value = item.get("value") if isinstance(item, dict) else item
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v == v else None                                   # NaN → None
def _necessary_bytes(nslot, H, I, E):
    read_b = nslot * H * BF16_BYTES + E * H * (2 * I) * BF16_BYTES
    write_b = nslot * (2 * I) * BF16_BYTES
    return read_b, write_b
def _three_axis_gaps(*, achieved_tf, achievable_tf, measured_us, nslot, H, I, E,
                     cu_count, pmc=None, measured_basis=None):
    gaps, evidence = {}, {}
    def _put(axis, value, definition, source, scope, unit="ratio", **extra):
        node = {"value": None if value is None else round(max(0.0, min(1.0, float(value))), 4),
                "unit": unit, "definition": definition, "source": source, "scope": scope}
        node.update(extra)
        if value is None:
            node["why_missing"] = "本口径所需度量缺失（不是 0）"
            gaps[axis] = None
        else:
            gaps[axis] = node["value"]
        evidence[axis] = node
    if achieved_tf is not None and achievable_tf:
        _put("compute", 1.0 - float(achieved_tf) / float(achievable_tf),
             GAP_AXIS_DOC["compute"],
             "achieved_tf=flops/measured_us（本模型算）；achievable_tf=%s"
             % (achievable_tf),
             "本卡/本形状/本次实测窗口",
             denominator={"kind": "same_shape_achievable_tf", "tf": float(achievable_tf),
                          "source": "调用方传入（discipline ①：必须是同形状实测可达）"},
             achieved_tf=round(float(achieved_tf), 2))
    else:
        _put("compute", None, GAP_AXIS_DOC["compute"],
             "缺 achieved_tf 或 achievable_tf", "本卡/本形状/本次实测窗口")
    tcc_miss = _pmc_counter(pmc, "TCC_MISS")
    wall_ns = None
    if isinstance(pmc, dict):
        try:
            wall_ns = float(pmc.get("wall_ns"))
        except (TypeError, ValueError):
            wall_ns = None
    if tcc_miss is not None and wall_ns and wall_ns > 0:
        dram_read_b = tcc_miss * DDR_GRANULE_B
        read_gbs = dram_read_b / (wall_ns * 1e-9) / 1e9
        _put("memory", 1.0 - read_gbs / PEAK_READ_GBS,
             "1 − 实测 DRAM 读带宽/纯读可达峰值；"
             "DRAM 读字节 = ΣTCC_MISS × %dB，时间 = PMC dispatch 跨度 EndNs−BeginNs。"
             "**只计读、不含写** ⇒ 是内存利用率的下界、Δm 的上界" % DDR_GRANULE_B,
             "PMC(TCC_MISS)+constants.yaml:stream_read_peak=%.0f GB/s" % PEAK_READ_GBS,
             "本卡/本 kernel/本次采集（tool=%s）" % ((pmc or {}).get("tool") or "unknown"),
             denominator={"kind": "streaming_read", "gbps": PEAK_READ_GBS,
                          "source": "constants.yaml:memory.stream_read_peak（纯读实测档，"
                                    "sclk 1350；与 write 1692 不可混用）"},
             measured={"dram_read_bytes": int(dram_read_b),
                       "read_gbs": round(read_gbs, 1),
                       "time_ns": wall_ns,
                       "time_caliber": "PMC dispatch 跨度 EndNs-BeginNs（不是 bench 耗时）"})
    elif measured_us is not None and measured_us > 0:
        read_b, write_b = _necessary_bytes(nslot, H, I, E)
        floor_us = read_b / (PEAK_READ_GBS * 1e3) + write_b / (PEAK_WRITE_GBS * 1e3)
        _put("memory", 1.0 - floor_us / float(measured_us),
             "1 − 必要字节内存地板/实测。必要字节= A(nslot×H×2B)+B(E×H×2I×2B) 读 "
             "+ C(nslot×2I×2B) 写；读分母=纯读 %.0f、写分母=纯写 %.0f GB/s（同口径实测档，"
             "不混用）。**下限口径**：未计 padding 重复读/L2 未命中放大/epilogue 额外写"
             % (PEAK_READ_GBS, PEAK_WRITE_GBS),
             "模型必要字节 + constants.yaml 实测带宽；measured_us 来源=%s"
             % (measured_basis or "未声明"),
             "本卡/本形状/本次实测窗口（未采 PMC ⇒ 不是实测带宽）",
             denominator={"kind": "streaming_read+write",
                          "gbps": {"read": PEAK_READ_GBS, "write": PEAK_WRITE_GBS},
                          "source": "constants.yaml:memory.stream_read_peak / "
                                    "measured_bandwidth.by_mode_gbs.write_only"},
             bytes_model={"read": int(read_b), "write": int(write_b),
                          "note": "必要字节下限（payload 口径），不是实测流量"})
    else:
        _put("memory", None, GAP_AXIS_DOC["memory"],
             "缺 measured_us 且无 PMC", "本卡/本形状/本次实测窗口")
    stall = _pmc_counter(pmc, "TCP_TCP_TA_DATA_STALL_CYCLES")
    grbm = _pmc_counter(pmc, "GRBM_COUNT")
    if stall is not None and grbm and grbm > 0:
        frac = stall / (float(cu_count) * grbm)
        extra = {"denominator": {"kind": "cu_x_grbm_cycles",
                                 "value": float(cu_count) * grbm,
                                 "source": "CU 数×GRBM_COUNT（cycle 口径）"}}
        wait_lds = _pmc_counter(pmc, "SQ_WAIT_INST_LDS")
        if wait_lds is not None:
            extra["aux_metrics"] = {
                "sq_wait_inst_lds_per_grbm": round(wait_lds / grbm, 2),
                "sq_wait_inst_lds_per_cu_cycle": round(wait_lds / (float(cu_count) * grbm), 3),
                "note": "wave 级等待事件，**未归一成 fraction**；只作变体间相对比较，"
                        "不许当绝对值或当占用率",
            }
        _put("latency", frac,
             "1 − 空闲占比 = stall fraction：Σ TCP_TCP_TA_DATA_STALL_CYCLES / "
             "(CU × GRBM_COUNT)，即 TA 数据缺失停顿的周期占比"
             "（op-profiling SKILL §三/§五 定义；只覆盖访存数据等待这一路，"
             "不含依赖/发射等待 —— 本机 PMC CSV 没有这两路的可比分母计数器）",
             "PMC(TCP_TCP_TA_DATA_STALL_CYCLES/GRBM_COUNT)+cu_count=%d" % cu_count,
             "本卡/本 kernel/本次采集（tool=%s）" % ((pmc or {}).get("tool") or "unknown"),
             **extra)
    else:
        _put("latency", None, GAP_AXIS_DOC["latency"],
             "无 PMC 采集 ⇒ 本机模型算不出有分母的 stall fraction（不许拿指令条数冒充）",
             "本卡/本形状/本次窗口")
    known = [a for a in GAP_AXES if gaps[a] is not None]
    meta = {
        "gap_kind": "advisory",
        "gap_note": ("只用于排序，**不用于宣布 bound / near_peak**；"
                     "三轴都小也不许 early-stop（到顶由 op-gate 两级天花板门另判）"),
        "gap_semantics": "Δ = 该轴上未达成比例（0=已贴该轴估计上限，1=完全未利用）；"
                         "大 ⇒ 建议先看该轴。advisory，不是判据",
        "gaps_degraded": len(known) != len(GAP_AXES),
        "gaps_unknown_axes": [a for a in GAP_AXES if gaps[a] is None],
        "gaps_known_count": len(known),
        "gap_evidence": evidence,
        "gap_order": advisory_axis_order({"gaps": gaps})["order"],
    }
    return gaps, meta
def _pmc_crosscheck(pmc, tile, cu_count):
    if not isinstance(pmc, dict):
        return None
    geo = pmc.get("geometry") or pmc.get("csv_metric_row") or {}
    def _num(k):
        try:
            return int(float(geo.get(k)))
        except (TypeError, ValueError):
            return None
    lds_pmc, wgr_pmc = _num("lds"), _num("wgr")
    vgpr_pmc, wave_pmc = _num("arch_vgpr"), _num("wave_size")
    BM, BK, BN = tile["BM"], tile["BK"], tile["BN"]
    lds_model = (BM * BK + BK * BN) * BF16_BYTES * tile["stages"]
    out = {
        "tool": pmc.get("tool"), "kernel": pmc.get("kernel"),
        "lds_bytes_model": int(lds_model),
        "lds_bytes_pmc": lds_pmc,
        "lds_match": (lds_pmc == lds_model) if lds_pmc is not None else None,
        "wave_size_model": WAVE_SIZE,
        "wave_size_pmc": wave_pmc,
        "wgr_threads_pmc": wgr_pmc,
        "arch_vgpr_pmc": vgpr_pmc,
        "residency_by_lds": (LDS_PER_CU // lds_pmc) if lds_pmc else None,
        "residency_by_vgpr": (VGPR_PER_CU // (wgr_pmc * vgpr_pmc)
                              if wgr_pmc and vgpr_pmc else None),
        "vgpr_budget_note": "这里用 constants.yaml:vgpr_per_cu=65536（非 768-VGPR 模式）；"
                            "本仓 kernel 若走 768-VGPR 预算需重算，故只作信号不作结论",
        "note": ("PMC 实测放置条件 vs 模型公式；不一致 ⇒ 回模型核对，**不许**在此改判据。"
                 "residency_* 是「按该资源单独算的上限」，不是实测驻留数"),
    }
    limits = [x for x in (out["residency_by_lds"], out["residency_by_vgpr"]) if x is not None]
    out["likely_limiter"] = ("vgpr" if out["residency_by_vgpr"] is not None
                             and out["residency_by_lds"] is not None
                             and out["residency_by_vgpr"] < out["residency_by_lds"]
                             else ("lds" if out["residency_by_lds"] is not None
                                   and out["residency_by_vgpr"] is not None else None))
    if limits:
        out["min_residency_bound"] = min(limits)
    return out
def advisory_axis_order(result):
    gaps = (result or {}).get("gaps") or {}
    known = []
    for axis in GAP_AXES:
        v = gaps.get(axis)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        known.append((axis, float(v)))
    known.sort(key=lambda kv: (-kv[1], GAP_AXES.index(kv[0])))
    return {"order": [a for a, _ in known],
            "gaps": {a: v for a, v in known},
            "kind": "advisory",
            "blocks": False,
            "usage": "只决定先看哪一轴；不许据此 early-stop",
            "unknown_axes": [a for a in GAP_AXES if a not in dict(known)]}
def derive_grouped_gemm(E, H, I, M, TOPK, route_counts, tile, cu_count,
                        achievable_tf, measured_us, *, achievable_basis=None,
                        a_layout_probe=None, tile_sweep=None,
                        pad_granularity=None, not_accounted=None,
                        measured_source=None, achievable_source=None,
                        pmc=None):
    E, H, I, M, TOPK = int(E), int(H), int(I), int(M), int(TOPK)
    if min(E, H, I, M, TOPK) <= 0:
        raise SystemExit("E/H/I/M/TOPK 必须为正，收到 %s" % ([E, H, I, M, TOPK],))
    if cu_count is None:
        cu_count = _cu_count()
    cu_count = int(cu_count)
    if cu_count <= 0:
        raise SystemExit("cu_count 必须为正")
    tile = _norm_tile(tile)
    BM, BN, BK = tile["BM"], tile["BN"], tile["BK"]
    nslot = M * TOPK
    n_n_tiles = _ceil_div(2 * I, BN)
    flops = 2 * nslot * H * (2 * I)
    warnings = []
    counts, w = _norm_counts(route_counts, E, nslot)
    warnings += w
    necessary_rows = nslot
    executed_rows, padding_waste = _row_padding(counts, PAD_CALIBER_ALIGN)
    executed_rows_block, padding_waste_block = _row_padding(counts, BM)
    align = int(pad_granularity or PAD_CALIBER_ALIGN)
    if align != PAD_CALIBER_ALIGN:
        executed_rows, padding_waste = _row_padding(counts, align)
        warnings.append("padding 口径被改成 %d 行（登记口径是 %d）" % (align, PAD_CALIBER_ALIGN))
    geo = _launch_geometry(tile, nslot, E, n_n_tiles)
    ctas = geo["block_slots"]
    cta_per_cu = ctas / float(cu_count)
    rounds = max(1, _ceil_div(ctas, cu_count))
    launch = {
        "n_n_tiles": geo["n_n_tiles"],
        "launch_ctas": geo["launch_ctas"],
        "launch_cta_per_cu": round(geo["launch_ctas"] / float(cu_count), 3),
        "lds_per_cta_kb": geo["lds_per_cta_kb"],
        "resident_cta_per_cu": geo["resident_cta_per_cu"],
        "waves": (_ceil_div(geo["launch_ctas"], cu_count * geo["resident_cta_per_cu"])
                  if geo["resident_cta_per_cu"] else None),
        "note": "真实 launch 几何（blk 维 × N-tile）；binding 判据用 block 维的 ctas",
    }
    if geo["resident_cta_per_cu"] == 0:
        warnings.append("当前 tile 的 LDS=%d B > 64 KB：编译器会 spill/降级，"
                        "这里的 waves 不可信" % geo["lds_per_cta_bytes"])
    denom_issue = None
    if achievable_tf is None:
        denom_issue = "缺 achievable_tf（同形状实测可达），不许用标称峰值替代"
    else:
        try:
            achievable_tf = float(achievable_tf)
        except (TypeError, ValueError):
            achievable_tf = None
            denom_issue = "achievable_tf 不是数：%r" % (achievable_tf,)
    if achievable_tf is not None and denom_issue is None:
        if achievable_tf <= 0:
            denom_issue = "achievable_tf ≤ 0：%r" % (achievable_tf,)
        elif achievable_basis in ("nominal", "large_shape_measured"):
            denom_issue = ("achievable_basis=%r：分母不是**同形状实测**可达"
                           "（large_shape 是 279 TF 那一档，nominal 更是不可复跑）"
                           % (achievable_basis,))
        elif achievable_tf > LARGE_SHAPE_ACHIEVABLE_TF * 1.02:
            denom_issue = ("achievable_tf=%.1f 超过本机大形状可达峰值 %.1f —— 疑似拿了标称/"
                           "写错口径的峰值当分母" % (achievable_tf, LARGE_SHAPE_ACHIEVABLE_TF))
    if achievable_basis is None and denom_issue is None:
        warnings.append("achievable_tf 未声明口径（achievable_basis=None）：按调用方"
                        "「同形状实测」处理；该值必须可复跑")
    elif achievable_basis not in (None, "same_shape_measured", "large_shape_measured", "nominal"):
        warnings.append("achievable_basis=%r 不是已知口径（same_shape_measured / "
                        "large_shape_measured / nominal）" % (achievable_basis,))
    achieved_tf = None
    gap = None
    if measured_us is not None and measured_us > 0:
        achieved_tf = flops / (measured_us * 1e-6) / 1e12
        if achievable_tf and achievable_tf > 0 and denom_issue is None:
            gap = achievable_tf / achieved_tf
            if gap < 1.0:
                denom_issue = ("achievable_tf/achieved_tf = %.2f < 1：实测比「可达」还快，"
                               "分母不可信" % gap)
                gap = None
    else:
        warnings.append("缺 measured_us：只能出预测态，binding=unknown")
    launch_ctas = launch["launch_ctas"]
    launch_cta_per_cu = launch["launch_cta_per_cu"]
    resident = launch["resident_cta_per_cu"]
    occ_ceiling_tf = (_occupancy_ceiling_tf(resident, achievable_tf)
                      if (denom_issue is None and achievable_tf) else None)
    if denom_issue is None and measured_us:
        evidence = _floors(flops, achievable_tf, float(measured_us),
                           executed_rows, necessary_rows,
                           launch_ctas, launch_cta_per_cu, cu_count, occ_ceiling_tf)
    else:
        evidence = {"compute_floor_us": None, "grid_floor_us": None,
                    "padding_floor_us": None, "occupancy_floor_us": None,
                    "measured_us": (float(measured_us) if measured_us else None),
                    "residual": None, "residual_ratio": None,
                    "note": "分母或实测缺失，地板不发布"}
    binding, binding_reason = _binding(
        float(measured_us) if measured_us else None,
        (evidence["compute_floor_us"] if evidence["compute_floor_us"] is not None else 0.0),
        launch_ctas, launch_cta_per_cu, resident, cu_count, ctas,
        padding_waste_block, denom_issue)
    gather_penalty = None
    gather_attributable = False
    gather_verdict = "untested"
    if a_layout_probe is not None:
        try:
            contig = float(a_layout_probe["contiguous_us"])
            indirect = float(a_layout_probe["indirect_us"])
            gather_penalty = (indirect - contig) / indirect if indirect else None
            gather_attributable = gather_penalty is not None and gather_penalty > 0.10
            gather_verdict = ("binding_by_paired_measurement" if gather_attributable
                              else "refuted_by_paired_measurement")
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            warnings.append("a_layout_probe 需要 {contiguous_us, indirect_us} 两个数，已忽略")
    if gather_attributable and binding not in ("compute",):
        binding, binding_reason = "gather", (
            "连续 A vs 间接 A 对照实测：间接 A 慢 %.1f%% (>10%%) ⇒ gather 是绑定约束"
            % (gather_penalty * 100))
    elif gather_penalty is not None and gather_penalty <= 0.10:
        binding_reason += "；gather 对照实测已被否（间接 A 只慢 %.2f%%）" % (gather_penalty * 100)
    tile_flat, tile_basis, tile_best_cfg, tile_spread = _tile_flatness(
        tile_sweep, float(measured_us) if measured_us else None, launch_ctas, cu_count)
    tile_is_lever = (tile_flat is False)
    layer, layer_why = _layer_of(
        binding, float(measured_us) if measured_us else None,
        evidence["compute_floor_us"] or 0.0, ctas, cu_count,
        launch_ctas, resident, tile_flat, tile_is_lever, tile_basis)
    _EXPECT_LAYER = {"grid_quantization": "interface_split", "occupancy": "implementation"}
    if binding in _EXPECT_LAYER and layer != _EXPECT_LAYER[binding]:
        warnings.append("一致性强制：binding=%s 但判据给出 layer=%s，"
                        "按『%s ⇒ %s』强制改写（两者不许矛盾）"
                        % (binding, layer, binding, _EXPECT_LAYER[binding]))
        layer = _EXPECT_LAYER[binding]
        layer_why = ("由一致性硬约束强制：binding=%s ⇒ layer=%s（判据不允许矛盾）"
                     % (binding, layer))
    ceiling = _ceiling(achievable_tf if denom_issue is None else None,
                       cta_per_cu, launch["resident_cta_per_cu"], achieved_tf)
    gaps, gap_meta = _three_axis_gaps(
        achieved_tf=achieved_tf, achievable_tf=achievable_tf,
        measured_us=float(measured_us) if measured_us else None,
        nslot=nslot, H=H, I=I, E=E, cu_count=cu_count, pmc=pmc,
        measured_basis=measured_source)
    pmc_crosscheck = _pmc_crosscheck(pmc, tile, cu_count)
    if not_accounted is None:
        not_accounted = list(DEFAULT_NOT_ACCOUNTED)
    else:
        not_accounted = [str(x) for x in not_accounted]
    withheld = bool(not_accounted) or binding == "unknown"
    if withheld:
        consumer_actions = ["gather_evidence"]
    else:
        consumer_actions = list(LAYER_ACTIONS[layer])
    if layer in ("unknown", "measured"):
        binding_confidence = "none"
    elif withheld:
        binding_confidence = "low"
    else:
        binding_confidence = "medium"
    result = {
        "E": E, "H": H, "I": I, "M": M, "TOPK": TOPK,
        "nslot": nslot, "flops": flops, "tile": tile,
        "necessary_rows": necessary_rows,
        "executed_rows": executed_rows,
        "padding_waste": round(padding_waste, 6) if padding_waste is not None else None,
        "padding_waste_64row": round(padding_waste, 6) if padding_waste is not None else None,
        "executed_rows_block": executed_rows_block,
        "padding_waste_block": (round(padding_waste_block, 6)
                                if padding_waste_block is not None else None),
        "padding_caliber": ("padding_waste/padding_waste_64row = 行粒度 %d 的登记口径；"
                            "padding_waste_block = tile.BM=%d 块级口径（真浪费，binding 用它）"
                            % (align, BM)),
        "ctas": ctas,                    # 兼容旧字段 = M-block 维，不是 launch CTA 数
        "ctas_block_dim": ctas,          # M-block 维：cdiv(nslot,BM)+E
        "cta_per_cu": round(cta_per_cu, 6),   # block 维 / CU（仅对账）
        "launch_ctas": launch_ctas,      # 真实 launch CTA 数 = ctas_block_dim × n_n_tiles
        "launch_cta_per_cu": launch_cta_per_cu,
        "resident_ctas_per_cu": resident,
        "waves": launch["waves"],
        "cu_count": cu_count,
        "rounds": rounds,
        "launch": launch,
        "achieved_tf": round(achieved_tf, 2) if achieved_tf is not None else None,
        "achievable_tf": (round(achievable_tf, 2) if achievable_tf is not None else None),
        "gap": round(gap, 2) if gap is not None else None,
        "ceiling": ceiling,
        "gaps": gaps,
        "gap_kind": gap_meta["gap_kind"],
        "gap_note": gap_meta["gap_note"],
        "gap_semantics": gap_meta["gap_semantics"],
        "gaps_degraded": gap_meta["gaps_degraded"],
        "gaps_unknown_axes": gap_meta["gaps_unknown_axes"],
        "gap_evidence": gap_meta["gap_evidence"],
        "gap_order": gap_meta["gap_order"],
        "pmc_crosscheck": pmc_crosscheck,
        "binding": binding,
        "bound": _bound_of(binding),
        "binding_reason": binding_reason,
        "binding_confidence": binding_confidence,
        "binding_evidence": evidence,
        "layer": layer,
        "layer_why": layer_why,
        "layer_actions": list(LAYER_ACTIONS[layer]),
        "tile_flat": tile_flat,
        "tile_flat_basis": tile_basis,
        "tile_best_cfg": tile_best_cfg,
        "tile_sweep_spread": round(tile_spread, 4) if tile_spread is not None else None,
        "not_accounted": not_accounted,
        "not_accounted_doc": {k: NOT_ACCOUNTED_DOC.get(k, "未建模（调用方声明）")
                              for k in not_accounted},
        "withheld_bound": withheld,
        "withheld_scope": ("quantitative_bound_only" if withheld else None),
        "consumer_actions": consumer_actions,
        "gather": {
            "attributable": gather_attributable,
            "verdict": gather_verdict,
            "penalty": round(gather_penalty, 5) if gather_penalty is not None else None,
            "requires": "连续A vs 间接A 同内核同形状对照实测（≥50 iters，median）",
            "model_must_not_infer": True,
        },
        "caliber": {
            "achievable_tf": {
                "value": (round(achievable_tf, 2) if achievable_tf is not None else None),
                "basis": achievable_basis or "caller_provided(same_shape_measured 未显式声明)",
                "must_be": "same_shape_measured",
                "large_shape_peak_tf": LARGE_SHAPE_ACHIEVABLE_TF,
            },
            "ctas": "block 维：cdiv(nslot,BM)+E；真实 launch_ctas 见 launch 段",
            "padding": "登记口径 64 行；块级 tile.BM 口径见 padding_waste_block",
        },
        "sources": {
            "measured_us": measured_source,
            "achievable_tf": achievable_source,
            "note": "构造数不许写成实测：来源不明就留 None（null = 未知，不是 0）",
        },
        "warnings": warnings,
        "model_limit": (
            "只建模 行 padding + occupancy（1 CTA/CU 占空锚点）+ 真实 launch grid + "
            "同形状可达算力地板；LDS bank conflict、非 MMA 指令发射/等待、DRAM 延迟与"
            "流水线填充、epilogue、sclk 档位、L2 复用均未建模（not_accounted，非 0）。"
            "口径：ctas/ctas_block_dim 是 M-block 维（=cdiv(nslot,BM)+E），真实 launch 是"
            "ctas_block_dim×n_n_tiles；padding_waste_64row(0.078) 是登记口径，"
            "padding_waste_block(0.156) 是 BM 块级真浪费（binding 用后者）。"
            "**占空锚点只有两个已知点**：1 CTA/CU → ~90 TF（opt 反推 + 实测验证）；"
            "2 CTA/CU → **unknown**（本形状无实测，不线性外推、不写「看起来 2 倍」）。"
            "反证：BK32/LDS32KB 变体（按 LDS 模型可驻 2）实测反而慢 2.2% ⇒ 只降 LDS 不够，"
            "occupancy 上限不能当精确预测。layer 的「tile 全平」若无 tile_sweep 实测则是"
            "结构性推断。不做绝对耗时预测；换形状/精度/卡/时钟必须重标 achievable_tf 与锚点。"
            "三轴 gaps 只用于排序（advisory），不是 bound 判据、不构成 early-stop；"
            "是否到顶由 op-gate 的两级天花板门另判（四个分母齐全才允许说）。"),
        "confidence": ("low" if (withheld or gap is None) else "medium"),
    }
    return result
ROOFLINE_SCHEMA = 1
ROOFLINE_FIELDS = (
    "binding", "bound", "layer", "layer_why", "binding_confidence",
    "nslot", "flops", "padding_waste", "padding_waste_64row", "padding_waste_block",
    "ctas", "ctas_block_dim", "launch_ctas", "launch_cta_per_cu",
    "resident_ctas_per_cu", "waves", "cu_count", "cta_per_cu",
    "achieved_tf", "achievable_tf", "gap", "ceiling", "binding_evidence",
    "not_accounted", "withheld_bound",
    "gaps", "gap_kind", "gap_note", "gap_semantics", "gaps_degraded",
    "gaps_unknown_axes", "gap_evidence", "gap_order", "pmc_crosscheck",
)
def to_roofline_json(result, card, shape, generated_by=None):
    import datetime
    out = {
        "schema": ROOFLINE_SCHEMA,
        "card": card,
        "shape": shape,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generated_by": generated_by or "op-roofline/models/grouped_gemm.py",
    }
    for k in ROOFLINE_FIELDS:
        out[k] = result.get(k)
    src = result.get("sources") or {}
    out["measured_source"] = src.get("measured_us")
    out["achievable_source"] = src.get("achievable_tf")
    out["context"] = {
        "tile": result.get("tile"),
        "launch": result.get("launch"),
        "padding_waste_block": result.get("padding_waste_block"),
        "tile_flat": result.get("tile_flat"),
        "tile_flat_basis": result.get("tile_flat_basis"),
        "binding_reason": result.get("binding_reason"),
        "layer_actions": result.get("layer_actions"),
        "consumer_actions": result.get("consumer_actions"),
        "gather": result.get("gather"),
        "warnings": result.get("warnings"),
        "model_limit": result.get("model_limit"),
    }
    return out
def write_roofline_json(result, card_dir, shape, path=None, generated_by=None):
    """写 <卡>/roofline.json 并返回路径。card_dir 为 None 时必须给 path。"""
    import json
    import os
    if path is None:
        if not card_dir:
            raise SystemExit("write_roofline_json 需要 card_dir 或显式 path")
        path = os.path.join(card_dir, "roofline.json")
    card = os.path.basename(os.path.abspath(card_dir)) if card_dir else None
    obj = to_roofline_json(result, card, shape, generated_by=generated_by)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path
def verdict(r, measured_us=None):
    """人读结论（derive.py 的通用打印路径会调它）。"""
    lines = []
    m = measured_us if measured_us is not None else r.get("binding_evidence", {}).get("measured_us")
    shape = ("grouped-gemm nslot=%s H=%s 2I=%s E=%s | tile BM=%s BN=%s BK=%s w%s s%s"
             % (r.get("nslot"), r.get("H"), 2 * r.get("I", 0), r.get("E"),
                r.get("tile", {}).get("BM"), r.get("tile", {}).get("BN"),
                r.get("tile", {}).get("BK"), r.get("tile", {}).get("warps"),
                r.get("tile", {}).get("stages")))
    lines.append(shape)
    lines.append("  CTA block 维=%s  launch_ctas=%s  resident=%.1f CTA/CU  waves=%s  cu=%s"
                 % (r.get("ctas_block_dim"), r.get("launch_ctas"),
                    r.get("resident_ctas_per_cu") or 0, r.get("waves"), r.get("cu_count")))
    lines.append("  cta_per_cu(block)=%.3f  cta_per_cu(launch)=%s  rounds=%s"
                 % (r.get("cta_per_cu") or 0, r.get("launch_cta_per_cu"), r.get("rounds")))
    lines.append("  padding=%s（64 行口径） / %s（BM 块级）  necessary_rows=%s executed_rows=%s"
                 % (r.get("padding_waste"), r.get("padding_waste_block"),
                    r.get("necessary_rows"), r.get("executed_rows")))
    lines.append("  achieved=%s TF / achievable=%s TF ⇒ gap=%s"
                 % (r.get("achieved_tf"), r.get("achievable_tf"), r.get("gap")))
    ce = r.get("ceiling") or {}
    lines.append("  ceiling(%s) = %s TF（grid 上界 %s / 占空上界 %s），实测 %s TF ⇒ 残差 %s%%"
                 % (ce.get("kind"), ce.get("max_tf_at_current_grid"),
                    ce.get("grid_bound_tf"), ce.get("occupancy_bound_tf"),
                    ce.get("measured_tf"), ce.get("residual_pct")))
    ev = r.get("binding_evidence") or {}
    lines.append("  地板：compute=%s  padding=%s  grid=%s  occupancy=%s µs  实测=%s µs  残差=%s"
                 % (ev.get("compute_floor_us"), ev.get("padding_floor_us"),
                    ev.get("grid_floor_us"), ev.get("occupancy_floor_us"),
                    ev.get("measured_us"), ev.get("residual")))
    lines.append("  ⇒ binding = **%s**（layer = %s）" % (r.get("binding"), r.get("layer")))
    lines.append("     %s" % r.get("binding_reason"))
    lines.append("     layer：%s" % r.get("layer_why"))
    gp = r.get("gaps") or {}
    if gp:
        lines.append("  三轴 gap（advisory，只排序不判停）：compute=%s memory=%s latency=%s"
                     "  degraded=%s  建议顺序=%s"
                     % (gp.get("compute"), gp.get("memory"), gp.get("latency"),
                        r.get("gaps_degraded"), r.get("gap_order")))
    lines.append("  withheld_bound=%s  consumer_actions=%s  not_accounted=%s"
                 % (r.get("withheld_bound"), r.get("consumer_actions"),
                    r.get("not_accounted")))
    lines.append("  gather: %s（不改模型只信对照实测）" % r.get("gather", {}).get("verdict"))
    if m is None:
        lines.append("  （未给实测：以上为预测态）")
    return "\n".join(lines)
def analyze(*args, **kwargs):
    if args:
        raise SystemExit(
            "grouped_gemm.analyze 只接受具名参数；derive.py 的通用 CLI 路径没有为 "
            "grouped-gemm 提供 route_counts/tile/achievable_tf 开关。"
            "请直接调 models/grouped_gemm.py 的 derive_grouped_gemm(**kwargs)，"
            "示例见 models/_calibrate_grouped_gemm.py。")
    allowed = set(MODEL_SPEC["args"]) | {
        "achievable_basis", "a_layout_probe", "tile_sweep",
        "pad_granularity", "not_accounted",
        "measured_source", "achievable_source", "pmc"}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise SystemExit("grouped_gemm.analyze 不认参数 %s（可用：%s）"
                         % (unknown, sorted(allowed)))
    missing = [k for k in MODEL_SPEC["args"] if k not in kwargs]
    if missing:
        raise SystemExit("grouped_gemm 模型需要显式参数 %s；derive.py 通用 CLI 未提供这些开关，"
                         "请直接调用 derive_grouped_gemm(...)" % missing)
    return derive_grouped_gemm(**kwargs)