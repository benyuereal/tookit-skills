"""grouped GEMM（MoE gate/up）的机器模型：形状 + 路由直方图 + tile → 绑定约束与分层归因。

本文件回答三个问题（机器可判，不靠 agent 灵光一现）：
  1. **binding**：这次实测的耗时先撞哪一类上限
     （compute / grid_quantization / padding / unknown；gather 只能由对照实测给出）。
  2. **layer**：撞的是「算法必要工作 / 当前拆分接口 / 当前实现多做工作」哪一层
     —— 决定下游该「换算法」「融合 / 重排 grid」还是「改实现」。
  3. **withheld_bound**：模型有没有资格发布定量上界（有未建模项就没有）。

形状（校准点，2026-12-02 真实实测，node3 / BW1101 / 64 CU / sclk 1200 MHz）：
  nslot = M×TOPK = 4096, H(K)=1024, 2I(N)=1024, E=8
  flops = 2×nslot×H×2I = 8589934592
  当前 Triton gemm1：BM128/BN128/BK64/w8/s2 → 单 kernel graph replay 实测 95.8 µs → 89.7 TF
  同形状 dense bf16 GEMM 实测可达 213.9 TF（**不是**大形状峰值 279 TF）
  路由直方图实测 [488,522,524,537,515,504,483,523]（和 = 4096，无空专家）

**三条硬纪律（代码里有断言/闸门，不是口号）**：
  ① `achievable_tf` 必须是**同形状实测**值，标称峰值 / 大形状峰值不许当分母。
     代码保障：`achievable_tf` 是必填位置参数（无默认值 —— 缺了 TypeError 而不是静默回退）；
     `achievable_basis` 显式声明 nominal / large_shape_measured 时直接判 unknown 并 withhold；
     数值超过本机大形状可达峰值（constants.yaml:compute.bf16_gemm_peak_tf）也直接判 unknown。
  ② `not_accounted` 非空时输出 `withheld_bound: true`，消费方只许 `gather_evidence`
     （`consumer_actions=["gather_evidence"]`）。**withhold 的是定量上界，不是定性判据**：
     binding / layer 仍可用于选方向，但不许引用「grid 量化解释了 X 倍」这类定量说法。
  ③ `gather` **不许由模型算出来**：结构性 binding 枚举 `_STRUCTURAL_BINDINGS` 里没有 gather，
     只有调用方传入「连续 A vs 间接 A」同内核同形状对照实测（`a_layout_probe`）且
     间接 A 慢 >10% 时才可能判 gather；无对照实测时 gather.attributable 恒为 False。

口径陷阱（本模型显式分两个口径，别混）：
  * `ctas` / `cta_per_cu` 是 **block 维口径**：现状 Triton grid 的 blk 维 =
    `cdiv(nslot, BM) + E`（=40；+E 覆盖「每专家各有一个尾部不满块」的最坏情况）。
    该 kernel 每个 blk 还要按 N 展开成 `(2I)//BN` 个程序，所以**真实 launch 的 CTA 数**是
    `launch_ctas = ctas × n_n_tiles`（M=2048 时 320，64 CU 上 5 波）。两个数都输出：
    binding 判据按任务卡口径用 `ctas`；`launch` 段给真实几何，供 op-opt / profiling 对账。
  * `padding_waste` 是**登记口径**（行粒度 64，见 `_row_padding`）；当前 tile.BM=128 的
    块级口径另列为 `padding_waste_block`（同一组路由直方图下 7.8% vs 15.6%）。

**ceiling（算力上限）由本模型给**，不是事后拿实测填：
    ceiling = min(achievable_tf × min(cta_per_cu, 1.0),  occupancy_ceiling_tf(resident))
  · 第一项 = 「网格只填了 cta_per_cu 份 CU」的上界（网格地板）；
  · 第二项 = 「每 CU 只驻 resident 个 CTA」的占空上界 —— 本卡 1 CTA/CU 的实测锚点是 ~90 TF
    （opt 2026-12-02 从 128×128 tile 反推，与 89.7 TF 实测对得上），2 CTA/CU 锚点是同形状
    dense 实测可达 213.9 TF。它把「为什么只能跑 89.7 TF」量化成一句可复算的话 ⇒
    下游才知道**改 tile 没用、要改 grid / 驻留**，而不是继续扫 tile。

**警告（EXECUTION-PLAN §1 已修正的硬结论）**：「tile/stage 扫参全平」**仅在 grid < CU 前提下成立**。
grid < CU 时机器被钉在 ctas/cu 的占空上，换 tile 不改变能驻留的 CTA 数 ⇒ 全平是**结构决定**的，
不是 tile 决定的。**不能把扫参饱和直接当作硬件极限**（hygon 原话）；要判 tile 是不是杠杆，
必须先把 grid 抬到 ≥ CU 再重扫。

不预测绝对耗时。它给的是「先撞哪个上限 + 撞在哪一层」，这足以决定下一刀往哪切，
且每个输入都能用可数的量复核（FLOPs / 直方图 / tile / 实测耗时 / 同形状可达分母）。
"""

MODEL_SPEC = {
    # derive.py 的动态分发契约：模型自己声明函数名与参数。
    # 注意 fn 不是 analyze —— grouped GEMM 需要 route_counts / tile / achievable_tf 这类
    # 通用 CLI 没有的输入；derive.py 要调它须走「按 MODEL_SPEC['fn'] 传 kwargs」的路径。
    "fn": "derive_grouped_gemm",
    "args": ["E", "H", "I", "M", "TOPK", "route_counts", "tile", "cu_count",
             "achievable_tf", "measured_us"],
    # peak 故意留空：discipline ① 禁止 derive.py 自动把任何峰值注入当分母，
    # 分母只能由调用方以「同形状实测值」显式传入。
    "peak": None,
    "bound": "mixed",
}

# ---- 机器常数（必须与 constants.yaml 同源；读不到设备就走回退值并打印来源）----
CU_FALLBACK = 64                    # constants.yaml:compute.cu_count（gfx938 实测）
CU_FALLBACK_SOURCE = "constants.yaml:compute.cu_count"
LDS_PER_CU = 65536                  # B，gfx938 每 CU 64 KB（constants.yaml:compute.lds_per_cu）
WAVE_SIZE = 64                       # constants.yaml:compute.wave_size
BF16_BYTES = 2
MFMA_FLOPS = 8192                   # 16×16×16 bf16 一条 = 8192 FLOP
# constants.yaml:compute.bf16_gemm_peak_tf：N=6144 大 GEMM 实测（achievable 口径，279 TF）。
# 只当 sanity 上限，**不许当同形状分母** —— 同形状（M=4096,N=1024,K=1024）实测可达是 213.9 TF。
LARGE_SHAPE_ACHIEVABLE_TF = 279.0
# 行 padding 的登记口径：见 _row_padding()（与 opt/diag.py 的 padding_BM64 同口径）。
PAD_CALIBER_ALIGN = 64

# ---- 占空上限锚点（1 CTA/CU vs 2 CTA/CU，2026-12-02 本卡实测两点）------------
# opt 报告 §7：128×128 tile 在 1 CTA/CU 下算力上限 ~90 TF，与实测 89.7 TF 对得上；
# 同形状 dense（2 CTA/CU 级驻留）实测可达 213.9 TF。两者比值即 1-CTA 占空系数：
#   occupancy_ceiling(1 CTA/CU)  = achievable_tf × OCCUPANCY_RATIO_1_CTA  ≈ 90 TF
#   occupancy_ceiling(≥2 CTA/CU) = achievable_tf                         ≈ 213.9 TF
# **这是本卡两点的经验式，不是物理定律**：换 tile / 换卡 / 换精度必须重测这两个锚点。
OCCUPANCY_RATIO_1_CTA = 90.0 / 213.9

# 结构性 binding 枚举 —— **故意不含 gather**：gather 只能由对照实测给出，不许模型算。
_STRUCTURAL_BINDINGS = ("compute", "grid_quantization", "padding", "unknown")
assert "gather" not in _STRUCTURAL_BINDINGS, \
    "gather 只能来自 a_layout_probe 对照实测，不许进结构性判据（discipline ③）"

# layer 枚举（hygon 分层成本模型 performance-limits-and-fusion.md:18-25）
_LAYERS = ("necessary_work", "interface_split", "implementation", "measured")
assert len(set(_LAYERS)) == 4
LAYER_ACTIONS = {
    "necessary_work": ["change_algorithm"],          # 算法必要工作量：只能换算法
    "interface_split": ["fuse_kernels", "regrid"],   # 当前拆分/接口：融合 / 重排 grid
    "implementation": ["rewrite_impl"],              # 实现多做工作：改实现
    "measured": [],                                  # 纯实测未归类：先补证据
}

# 未建模项：显式列出来，**不当 0**。binding 为结构性判定时这些项仍然存在，
# 所以 withheld_bound 依旧为 True（见 discipline ②）。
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
    """按行粒度 align 把每专家 token 槽数向上取整，返回 (executed_rows, padding_waste)。

    **口径说明（重要，别把两个数混用）**：
      * align = 64：登记口径。2026-12-02 opt 的 diag 探针（tools/diag.py）按
        BM∈{64,128,256} 各算一遍 `sum(ceil(c/BM)*BM)/nslot - 1`；任务卡登记的
        `padding_waste=7.8%` / `executed_rows=4416` 对应的是 **BM=64 那一档**。
      * align = tile["BM"]（现状 128）：当前 kernel 真实块级口径 ——
        `_block_map` 按 `ceil(c/BM)` 走块，同一组直方图下是 4736 行 / 15.6%。

    两个口径都输出；binding 判据用登记口径（与历史数据、任务卡一致），
    `padding_waste_block` 供 op-opt 按当前 tile 复核。
    """
    n = sum(counts)
    executed = sum(_ceil_div(c, align) * align for c in counts)
    waste = (executed / float(n) - 1.0) if n else None
    return executed, waste


def _launch_geometry(tile, nslot, E, n_n_tiles):
    """现状 Triton kernel 的 launch 几何：blk 维 × N-tile 展开。

    证据（卡内 kernels.py / impl.py）：`nbm1 = cdiv(M*TOPK, BM) + E`，
    `grid = nbm1 * ((2*I)//BN)`；kernel 里 `blk = pid // nb_n`。M=2048 时 40×8 = 320 CTA。
    """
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
            ctas, cu_count):
    """三个地板 + 残差。时间单位 µs。

    compute_floor : 按**同形状实测可达**算的算力地板
    padding_floor : 把行 padding 的额外工作也算进去（必要工作量 × executed/necessary）
    grid_floor    : 只驻 min(ctas, cu_count) 个 CTA 时的地板（网格把机器钉住的代价）
    """
    compute_us = flops / (achievable_tf * 1e12) * 1e6
    pad_ratio = (executed_rows / float(necessary_rows)) if necessary_rows else 1.0
    padding_us = compute_us * pad_ratio
    engaged = max(1, min(ctas, cu_count))
    grid_us = padding_us * (cu_count / float(engaged))
    resid = measured_us - max(compute_us, padding_us, grid_us)
    return {
        "compute_floor_us": round(compute_us, 2),
        "padding_floor_us": round(padding_us, 2),
        "grid_floor_us": round(grid_us, 2),
        "measured_us": round(measured_us, 2),
        "residual": round(resid, 2),
        "residual_ratio": round(resid / measured_us, 3) if measured_us else None,
        "note": ("grid_floor 按 block 维口径：只驻 min(ctas,cu_count) 个 CTA 的代价；"
                 "真实 launch 是 ctas×n_n_tiles 个 CTA（见 launch 段），"
                 "不要把 grid_floor 当真实 launch 的上界"),
    }


def _tile_flatness(tile_sweep, measured_us, ctas, cu_count):
    """判断「换 tile 是不是杠杆」。返回 (tile_flat, basis, best_cfg, spread)。

    flat = 最好的一组其它配置相对当前也拿不到 >10% 收益。
    没有扫描证据时：grid < CU 则结构性推断 flat（grid 已小于 CU 时，换 tile 不改变
    能驻留的 CTA 数）；否则返回 None（不知道）。
    """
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
    if ctas < cu_count:
        return True, ("grid（block 维）= %d < CU %d ⇒ 换 tile 不改变可驻留 CTA 数，"
                      "结构性推断 tile 全平（无扫描证据）" % (ctas, cu_count)), None, None
    return None, "无 tile 扫描证据，且 grid ≥ CU，无法判断 tile 是否全平", None, None


def _occupancy_ceiling_tf(resident_cta_per_cu, achievable_tf):
    """每 CU 驻留 resident 个 CTA 时的占空算力上限（TF）。

    锚点（2026-12-02 本卡实测两点，见 OCCUPANCY_RATIO_1_CTA 注释）：
      1 CTA/CU  → achievable_tf × 0.4208（≈ 90 TF，opt 反推 + 89.7 TF 实测验证）
      ≥2 CTA/CU → achievable_tf（同形状 dense 实测可达 213.9 TF）
    resident=1 与 2 之间线性插值（整数驻留一般只取 1/2/3）。**经验式，不是物理定律。**
    """
    if not resident_cta_per_cu or resident_cta_per_cu <= 0 or not achievable_tf:
        return None
    r = float(resident_cta_per_cu)
    if r >= 2.0:
        return achievable_tf
    ratio = OCCUPANCY_RATIO_1_CTA + (1.0 - OCCUPANCY_RATIO_1_CTA) * (r - 1.0)
    return achievable_tf * max(0.0, min(1.0, ratio))


def _ceiling(achievable_tf, cta_per_cu, resident_cta_per_cu, achieved_tf):
    """算力上限推导（把「为什么只能跑 89.7 TF」量化）。

    grid_bound_tf      = achievable_tf × min(cta_per_cu, 1.0)   （网格只填了这么多份 CU）
    occupancy_bound_tf = 每 CU 只驻 resident 个 CTA 的占空上界（1 CTA/CU ≈ 90 TF）
    max_tf_at_current_grid = min(上面两个)  —— 当前 grid + 当前驻留能到的上限
    residual_pct = (实测 TF - 上限)/上限；接近 0 说明这个上限解释住了实测。
    """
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
    up = ("grid 40 → 128 CTA（cta_per_cu 0.625→2）**且** LDS 压到 ≤32KB 让驻留到 2 CTA/CU，"
          "两个上限同时抬到 achievable_tf ≈ %.1f TF；只加 grid 不改驻留，仍被 1 CTA/CU 的 "
          "%.1f TF 占空上限钉住" % (achievable_tf, occ_bound if occ_bound else 0.0))
    return {
        "kind": "cta_per_cu_bound",
        "max_tf_at_current_grid": round(max_tf, 1) if max_tf is not None else None,
        "formula": "min(achievable_tf × min(cta_per_cu, 1.0), "
                   "occupancy_ceiling_tf(resident_cta_per_cu))",
        "grid_bound_formula": "achievable_tf × min(cta_per_cu, 1.0)",
        "grid_bound_tf": round(grid_bound, 1),
        "occupancy_bound_tf": round(occ_bound, 1) if occ_bound is not None else None,
        "measured_tf": round(achieved_tf, 2) if achieved_tf is not None else None,
        "residual_pct": round(residual, 1) if residual is not None else None,
        "upgrade_path": up,
        "note": ("occupancy 上限是**本卡两点经验锚**（1 CTA/CU ≈90 TF、2 CTA/CU ≈213.9 TF），"
                 "不是物理定律；换 tile/换卡必须重测锚点"),
    }


def _binding(measured_us, compute_floor_us, ctas, cu_count, cta_per_cu,
             padding_waste, denom_issue):
    """binding 判定表（严格按任务卡）：

      compute           measured ≤ compute_floor × 1.3
      grid_quantization cta_per_cu < 2 或 ctas < cu_count
      padding           padding_waste > 0.10
      gather            **只能**由 a_layout_probe 对照实测提升（见主函数）
      unknown           分母缺失 / 缺实测 / 其它都不成立
    """
    if denom_issue:
        return "unknown", "分母不可用：%s" % denom_issue
    if measured_us is None or measured_us <= 0:
        return "unknown", "缺 measured_us（没有实测就没有绑定约束）"
    if measured_us <= compute_floor_us * 1.3:
        return "compute", ("measured %.2f µs ≤ compute_floor %.2f µs × 1.3 ⇒ 已贴同形状可达"
                           "算力地板（分母=同形状实测可达）" % (measured_us, compute_floor_us))
    if cta_per_cu < 2 or ctas < cu_count:
        return "grid_quantization", ("cta_per_cu=%.3f < 2（ctas=%d，cu=%d）⇒ 网格不够 CU 填，"
                                     "多出来的时间先归 grid 量化"
                                     % (cta_per_cu, ctas, cu_count))
    if padding_waste is not None and padding_waste > 0.10:
        return "padding", ("padding_waste=%.1f%% > 10%% ⇒ 按专家切块的尾部浪费是主因"
                           % (padding_waste * 100))
    return "unknown", "compute / grid / padding 三条结构性判据都不成立，差距归未建模项"


def _bound_of(binding):
    """把本模型的 binding 映射成 op 引擎（loop.py / bound-to-class.yaml）认的 bound。

    引擎的口径只有 compute / memory / mixed 三值：
      binding=compute                 → compute
      binding=grid_quantization/padding/unknown/gather → mixed
        （compute 与 memory 两个地板都没顶到 = 挡路的是第三样东西：拆分/延迟/占用率）
    """
    if binding == "compute":
        return "compute"
    return "mixed"


def _layer_of(binding, measured_us, compute_floor_us, ctas, cu_count,
              tile_flat, tile_is_lever, tile_basis):
    """layer 判定（hygon 分层成本模型，判据严格按 EXECUTION-PLAN §10.4 / T-A）：

      interface_split : cta_per_cu < 1 且换 tile 不改变驻留 CTA 数（grid < CU，机器被钉死）
      implementation  : cta_per_cu ≥ 2 但仍到不了 compute_floor（实现多做了工作）
      necessary_work  : measured ≈ compute_floor（贴着算力地板）
      measured        : 分母缺失 / 落在 1~2 之间 / 判据都不成立，未归类

    **interface_split 与 implementation 的分界是 cta_per_cu**，不是「谁看着像」：
    判错会让下游去删多余拷贝（收益小）而不是改 grid（预期 1.6×）。
    """
    if measured_us is None or not compute_floor_us:
        return "measured", "分母或实测缺失，无法归类：先补证据（%s）" % (tile_basis or "")
    cta_per_cu = ctas / float(cu_count)
    if measured_us <= compute_floor_us * 1.3:
        return "necessary_work", (
            "measured %.2f µs ≈ compute_floor %.2f µs（≤1.3×）⇒ 剩下的是**算法必要工作量**"
            "（同样 FLOPs，换 tile / 改实现都到不了更低；只能换算法）"
            % (measured_us, compute_floor_us))
    if cta_per_cu < 1 and tile_flat:
        return "interface_split", (
            "cta_per_cu=%.3f < 1：block 维 grid 只有 %d 个 CTA 槽而 CU 有 %d，机器先被钉在 "
            "%.1f%%；%s ⇒ 多出来的时间是**当前拆分/接口**的交接，不是 implementation "
            "—— implementation 的判据是 cta_per_cu ≥ 2 却仍到不了 compute_floor，"
            "本形状 cta_per_cu=%.3f 根本不满足；且「换 tile 有 >10%% 收益」也不成立。"
            "动作：融合 / 重排 grid，不是继续调 tile。"
            % (cta_per_cu, ctas, cu_count, cta_per_cu * 100, tile_basis, cta_per_cu))
    if cta_per_cu >= 2:
        return "implementation", (
            "cta_per_cu=%.2f ≥ 2（网格/驻留都够）却仍到不了 compute_floor ⇒ 这是**当前实现**"
            "多做了工作（多余拷贝 / 重复计算 / 低效数据通路），先改实现：%s"
            % (cta_per_cu, tile_basis))
    if tile_is_lever:
        return "implementation", (
            "tile 扫描显示还有 >10%% 可挖（%s）⇒ 这是**当前实现**的问题：先改实现，别换算法/拆分"
            % tile_basis)
    if binding == "padding":
        return "interface_split", (
            "binding=padding（按专家切块的尾部浪费）属于拆分/接口层；%s" % tile_basis)
    if binding == "gather":
        return "implementation", (
            "对照实测显示间接 A 明显更慢 ⇒ 当前实现的 gather 数据通路问题，改实现")
    return "measured", ("cta_per_cu=%.2f 落在 1~2 之间、四条判据都不成立 —— 未归类，"
                        "先补证据（%s）" % (cta_per_cu, tile_basis or ""))


def derive_grouped_gemm(E, H, I, M, TOPK, route_counts, tile, cu_count,
                        achievable_tf, measured_us, *, achievable_basis=None,
                        a_layout_probe=None, tile_sweep=None,
                        pad_granularity=None, not_accounted=None,
                        measured_source=None, achievable_source=None):
    """grouped GEMM（gate/up）的 binding + layer 判定。返回 dict（JSON 可序列化）。

    参数
    ----
    E, H, I, M, TOPK : 形状。nslot = M×TOPK，K = H，N = 2I。
    route_counts     : 每专家 token 槽数（bincount 实测值）；None = 均匀路由假设。
    tile             : {"BM","BN","BK","warps","stages"}。
    cu_count         : CU 数；None 时走设备查询（退化路径会打来源）。
    achievable_tf    : **同形状实测**可达算力（TF）。必填、无默认值 —— 这是 discipline ①
                       的代码保障：缺了直接 TypeError，标称峰值没有机会被静默塞进来。
    measured_us      : 本次实测耗时（µs）。

    可选
    ----
    achievable_basis : 分母口径声明："same_shape_measured"（推荐）/
                       "large_shape_measured" / "nominal"。后两者直接判 unknown + withhold。
    a_layout_probe   : {"contiguous_us":…, "indirect_us":…} 连续 A vs 间接 A 对照实测。
                       **不给就永远不会判 gather**（discipline ③）。
    tile_sweep       : [{"cfg":…,"measured_us":…}, …] tile/stage 扫描实测，用于判 tile 是否全平。
    pad_granularity  : 行 padding 粒度；缺省用登记口径 PAD_CALIBER_ALIGN=64。
    not_accounted    : 未建模项，缺省 ["lds_conflict","issue_stall"]；非空 ⇒ withheld_bound=True。
    """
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

    # ---- 分母闸门（discipline ①）---------------------------------------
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

    # ---- 吞吐与地板 ------------------------------------------------------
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

    if denom_issue is None and measured_us:
        evidence = _floors(flops, achievable_tf, float(measured_us),
                           executed_rows, necessary_rows, ctas, cu_count)
    else:
        evidence = {"compute_floor_us": None, "grid_floor_us": None,
                    "padding_floor_us": None,
                    "measured_us": (float(measured_us) if measured_us else None),
                    "residual": None, "residual_ratio": None,
                    "note": "分母或实测缺失，地板不发布"}

    binding, binding_reason = _binding(
        float(measured_us) if measured_us else None,
        (evidence["compute_floor_us"] if evidence["compute_floor_us"] is not None else 0.0),
        ctas, cu_count, cta_per_cu, padding_waste, denom_issue)

    # ---- gather：只认对照实测（discipline ③）-----------------------------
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

    # ---- layer（hygon 四层）---------------------------------------------
    tile_flat, tile_basis, tile_best_cfg, tile_spread = _tile_flatness(
        tile_sweep, float(measured_us) if measured_us else None, ctas, cu_count)
    tile_is_lever = (tile_flat is False)
    layer, layer_why = _layer_of(
        binding, float(measured_us) if measured_us else None,
        evidence["compute_floor_us"] or 0.0, ctas, cu_count,
        tile_flat, tile_is_lever, tile_basis)

    # ---- 一致性硬约束：grid 受限 ⇒ layer 必须是 interface_split -----------
    # 两条判据分开算，但语义上不许矛盾：binding=grid_quantization 说明先撞的是
    # 「网格/拆分」而不是「实现多做工作」，layer 若是 implementation 就是自相矛盾。
    if binding == "grid_quantization" and layer != "interface_split":
        warnings.append("一致性强制：binding=grid_quantization 但判据给出 layer=%s，"
                        "按『grid 受限 ⇒ interface_split』强制改写（两者不许矛盾）" % layer)
        layer = "interface_split"
        layer_why = ("cta_per_cu=%.3f < 1 且 grid<CU ⇒ 先撞的是拆分/接口，"
                     "不是实现多做工作（由一致性硬约束强制，判据不允许矛盾）"
                     % (ctas / float(cu_count)))

    # ---- ceiling（算力上限推导）------------------------------------------
    ceiling = _ceiling(achievable_tf if denom_issue is None else None,
                       cta_per_cu, launch["resident_cta_per_cu"], achieved_tf)

    # ---- 发布纪律（discipline ②）----------------------------------------
    if not_accounted is None:
        not_accounted = list(DEFAULT_NOT_ACCOUNTED)
    else:
        not_accounted = [str(x) for x in not_accounted]
    withheld = bool(not_accounted) or binding == "unknown"
    if withheld:
        consumer_actions = ["gather_evidence"]
    else:
        consumer_actions = list(LAYER_ACTIONS[layer])

    result = {
        # --- 形状与 tile
        "E": E, "H": H, "I": I, "M": M, "TOPK": TOPK,
        "nslot": nslot, "flops": flops, "tile": tile,
        # --- 行 padding（两个口径都出）
        "necessary_rows": necessary_rows,
        "executed_rows": executed_rows,
        "padding_waste": round(padding_waste, 6) if padding_waste is not None else None,
        "executed_rows_block": executed_rows_block,
        "padding_waste_block": (round(padding_waste_block, 6)
                                if padding_waste_block is not None else None),
        "padding_caliber": ("executed_rows/padding_waste = 行粒度 %d 的登记口径；"
                            "tile.BM=%d 的块级口径见 *_block" % (align, BM)),
        # --- 网格（block 维口径 + 真实 launch 几何）
        "ctas": ctas,
        "cta_per_cu": round(cta_per_cu, 6),
        "cu_count": cu_count,
        "rounds": rounds,
        "launch": launch,
        # --- 吞吐与 gap
        "achieved_tf": round(achieved_tf, 2) if achieved_tf is not None else None,
        "achievable_tf": (round(achievable_tf, 2) if achievable_tf is not None else None),
        "gap": round(gap, 2) if gap is not None else None,
        # --- 算力上限推导（把「为什么只能跑 X TF」量化）
        "ceiling": ceiling,
        # --- 判定
        "binding": binding,
        # 引擎（loop.py 的 bound-to-class.yaml）只认 compute/memory/mixed，这里给它可消费的别名
        "bound": _bound_of(binding),
        "binding_reason": binding_reason,
        "binding_evidence": evidence,
        "layer": layer,
        "layer_why": layer_why,
        "layer_actions": list(LAYER_ACTIONS[layer]),
        "tile_flat": tile_flat,
        "tile_flat_basis": tile_basis,
        "tile_best_cfg": tile_best_cfg,
        "tile_sweep_spread": round(tile_spread, 4) if tile_spread is not None else None,
        # --- 未建模项与发布纪律
        "not_accounted": not_accounted,
        "not_accounted_doc": {k: NOT_ACCOUNTED_DOC.get(k, "未建模（调用方声明）")
                              for k in not_accounted},
        "withheld_bound": withheld,
        "withheld_scope": ("quantitative_bound_only" if withheld else None),
        "consumer_actions": consumer_actions,
        # --- gather（只登记，不由模型算）
        "gather": {
            "attributable": gather_attributable,
            "verdict": gather_verdict,
            "penalty": round(gather_penalty, 5) if gather_penalty is not None else None,
            "requires": "连续A vs 间接A 同内核同形状对照实测（≥50 iters，median）",
            "model_must_not_infer": True,
        },
        # --- 口径与模型边界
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
            "只建模 行 padding + grid 量化 + 同形状可达算力地板；LDS bank conflict、"
            "非 MMA 指令发射/等待、DRAM 延迟与流水线填充、epilogue、sclk 档位、L2 复用"
            "均未建模（not_accounted，非 0）。ctas 是 block 维口径，真实 launch CTA 更多；"
            "padding_waste 的 64 行口径与 BM 块级口径不相等。layer 的「tile 全平」若无 "
            "tile_sweep 实测则是结构性推断。不做绝对耗时预测；换形状/精度/卡/时钟必须重标 "
            "achievable_tf。"),
        "confidence": ("low" if (withheld or gap is None) else "medium"),
    }
    return result


# --------------------------------------------------------------------------- #
# roofline.json 落盘（跨任务契约：derive.py 写 <卡>/roofline.json，diagnose 从文件读 layer）
# --------------------------------------------------------------------------- #
ROOFLINE_SCHEMA = 1
ROOFLINE_FIELDS = (
    "binding", "bound", "layer", "layer_why",
    "nslot", "flops", "padding_waste", "ctas", "cu_count", "cta_per_cu",
    "achieved_tf", "achievable_tf", "gap", "ceiling", "binding_evidence",
    "not_accounted", "withheld_bound",
)


def to_roofline_json(result, card, shape, generated_by=None):
    """把模型结果包成 <卡>/roofline.json 的契约格式（schema=1）。

    **null = 未知，不是 0**；`not_accounted` 非空时 `withheld_bound=true` 原样带出，
    消费方（diagnose）看到 withheld_bound 会拒绝 explore。
    `measured_source` / `achievable_source` 必须从调用方带过来（不许把构造数写成实测）。
    """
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
    # 诊断要用的其余上下文（不替代上面契约字段）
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
    lines.append("  CTA(block 维)=%s  cta_per_cu=%.3f  cu=%s  rounds=%s | 真实 launch CTA=%s waves=%s"
                 % (r.get("ctas"), r.get("cta_per_cu") or 0, r.get("cu_count"),
                    r.get("rounds"), r.get("launch", {}).get("launch_ctas"),
                    r.get("launch", {}).get("waves")))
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
    lines.append("  地板：compute=%s µs  padding=%s µs  grid=%s µs  实测=%s µs  残差=%s"
                 % (ev.get("compute_floor_us"), ev.get("padding_floor_us"),
                    ev.get("grid_floor_us"), ev.get("measured_us"), ev.get("residual")))
    lines.append("  ⇒ binding = **%s**（layer = %s）" % (r.get("binding"), r.get("layer")))
    lines.append("     %s" % r.get("binding_reason"))
    lines.append("     layer：%s" % r.get("layer_why"))
    lines.append("  withheld_bound=%s  consumer_actions=%s  not_accounted=%s"
                 % (r.get("withheld_bound"), r.get("consumer_actions"),
                    r.get("not_accounted")))
    lines.append("  gather: %s（不改模型只信对照实测）" % r.get("gather", {}).get("verdict"))
    if m is None:
        lines.append("  （未给实测：以上为预测态）")
    return "\n".join(lines)


def analyze(*args, **kwargs):
    """derive.py 通用入口的兼容垫片。

    derive.py 现有 CLI 只给 sparse-mla / mqa-logits 提供了参数，没有
    `--route-counts / --tile / --achievable-tf`；grouped-gemm 需要这些，
    所以从 CLI 直接调会得到一条明确的 SystemExit（而不是 AttributeError）。
    """
    if args:
        raise SystemExit(
            "grouped_gemm.analyze 只接受具名参数；derive.py 的通用 CLI 路径没有为 "
            "grouped-gemm 提供 route_counts/tile/achievable_tf 开关。"
            "请直接调 models/grouped_gemm.py 的 derive_grouped_gemm(**kwargs)，"
            "示例见 models/_calibrate_grouped_gemm.py。")
    allowed = set(MODEL_SPEC["args"]) | {
        "achievable_basis", "a_layout_probe", "tile_sweep",
        "pad_granularity", "not_accounted",
        "measured_source", "achievable_source"}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise SystemExit("grouped_gemm.analyze 不认参数 %s（可用：%s）"
                         % (unknown, sorted(allowed)))
    missing = [k for k in MODEL_SPEC["args"] if k not in kwargs]
    if missing:
        raise SystemExit("grouped_gemm 模型需要显式参数 %s；derive.py 通用 CLI 未提供这些开关，"
                         "请直接调用 derive_grouped_gemm(...)" % missing)
    return derive_grouped_gemm(**kwargs)
