#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""opt_matrix —— 传统优化手段阶梯（P0–P3）的**可执行决策矩阵**。

## 它和 escalation 的分工

| 模块 | 管什么 |
|---|---|
| `escalation.py` | **什么时候该晋级**（同层无进展 / 结构天花板 / 跳级）|
| `opt_matrix.py`（本模块） | **每一层具体做什么、什么时候必须停**（传统手段的止损铁律）|
| `p4-algorithmic.yaml` | P4 创新算法（数据加载重叠 / 等价变换 / 减少中间落地）|

合起来覆盖 P0–P4 的完整手段阶梯：
```
P0 换库/编译/精度      ← 传统（本模块）
P1 融合/消中间写回/消 launch
P2 访存/并行度微调     ← 海光卡近死路，快速穿越
P3 ISA/指令级          ← MFMA / shuffle / 向量化 / 软件流水
P4 创新性算法          ← 另一个目录（p4-algorithmic.yaml）
```

## 业主口径（2026-12-04）

> 「下面是传统的 P1 到 P4 的优化手段，你也形成文档，这样我们优化手段阶梯就覆盖到了
>   P1 到 P4。你用代码实现好。」
>
> 「**打满（85%+）即停**的铁律」：
> · HBM 带宽实测 > **85%** → 触顶，停止调优
> · TC 算力实测 > **75%** → 触顶，停止调优
> · 库性能达理论 **90%** → 任务结束
> · 本卡（海光 DCU）P2 已近死路 → **快速穿越 P2，不在 LDS 切块上死磕**

## 设计原则

1. **止损条件是硬门**：命中即返回"停止/触顶"，不再是建议
2. **每层只做该层的事**：P0 不写代码（换库/改 flag），P3 才动指令
3. **判据全部机器可核**：利用率来自 `roofline.json` / `floor.py`，不来自散文
4. **缺数据不猜**：利用率算不出来就明确标 `unknown`，不假装达标或未达标
"""
from __future__ import annotations

import json
from pathlib import Path

# ── 硬止损阈值（业主口径，改这里等于改判定）──
#
# ★ 带宽利用率上限**不是常数**，按 M 分档（业主 2026-12-04）：
#     M=1 要求 ≥95%，M≥160 在 ≥70% 左右，中间是梯度。
#   原因：M=1（decode）几乎没有计算可掩盖访存，吃满带宽才算到位；
#         M 大（prefill）计算与带宽互抢，70% 已接近该 shape 可达上限。
#   用同一个常数判所有 M 会**双向误判**：小 M 该停没停、大 M 该停却在逼。
_COMPUTE_CEILING = 0.75    # TC/FFMA 算力利用率 > 75% → 触顶（暂不分档）
LIB_CEILING = 0.90         # 库性能 / 理论极限 ≥ 90% → 任务结束
TILE_SWEEP_FLAT = 0.005    # tile 扫描极差 < 0.5% → 参数调优已死

#: M 分档默认值（与 `references/ceiling-by-m.yaml` 一致；文件优先）。
_DEFAULT_BW_TIERS = ((1, 0.95), (8, 0.90), (32, 0.85), (160, 0.70), (8192, 0.70))
_CEILING_FILE = (Path(__file__).resolve().parents[1] / "skills" / "auto-iteration"
                 / "references" / "ceiling-by-m.yaml")
_TIERS_CACHE = None


def _load_bw_tiers() -> tuple:
    """读 M 分档表。文件读不到就用内置默认（同一份数值）。"""
    global _TIERS_CACHE
    if _TIERS_CACHE is not None:
        return _TIERS_CACHE
    tiers = _DEFAULT_BW_TIERS
    try:
        import yaml as _y
        d = _y.safe_load(_CEILING_FILE.read_text(encoding="utf-8")) or {}
        rows = [(int(t.get("m")), float(t.get("min_util")))
                for t in (d.get("tiers") or [])
                if isinstance(t, dict) and t.get("m") is not None
                and t.get("min_util") is not None]
        if rows:
            tiers = tuple(sorted(rows))
    except Exception:                                        # noqa: BLE001
        pass
    _TIERS_CACHE = tiers
    return tiers


def bw_ceiling_for_m(m) -> float:
    """按 M 取带宽利用率触顶阈值。**分档点之间线性插值**。

    · m 未知（None/0/解析失败）→ 用**最保守（最高）**阈值，不是最宽松的
      （判据纪律：不知道就别轻易宣布触顶，但也别用低标准放行）
    · m ≤ 第一档 → 第一档值；m ≥ 最后一档 → 最后一档值
    """
    tiers = _load_bw_tiers()
    if not tiers:
        return 0.85
    try:
        m = float(m) if m is not None else None
    except (TypeError, ValueError):
        m = None
    if m is None or m <= 0:
        return float(tiers[0][1])          # 最保守
    if m <= tiers[0][0]:
        return float(tiers[0][1])
    if m >= tiers[-1][0]:
        return float(tiers[-1][1])
    for (m0, u0), (m1, u1) in zip(tiers, tiers[1:]):
        if m0 <= m <= m1:
            if m1 == m0:
                return float(u1)
            t = (m - m0) / (m1 - m0)
            return float(u0 + (u1 - u0) * t)
    return float(tiers[-1][1])


def parse_m(shapes: dict, roofline: dict, card=None) -> int | None:
    """解析该卡的 M。**解析不到返回 None**（不猜）。

    来源优先级：`roofline.shape.M` → 卡 `shapes.yaml` 单档的 M →
    形状名里的数字（`decode-m1`/`pub-2048`/`prefill-8k`）。
    """
    import re as _re
    # ★ 2026-12-05：**`S` 也算 M**。decode/attention 类卡的 shapes.yaml 用
    # `S`（query token 数）而不是 `M`，两者在带宽分档里是同一个量。
    # 原来只认 `M` ⇒ op-flash-mla（params 只有 S=32）恒解析出 None ⇒
    # 带宽目标没有分档依据 ⇒ perf gate 判 unknown ⇒ 一律放行收工。
    for src in (roofline.get("shape") or {}, shapes or {}):
        if isinstance(src, dict):
            v = src.get("M") or src.get("S")
            if not isinstance(v, int) or v <= 0:
                p = src.get("params") or {}
                v = p.get("M") or p.get("S")
            if isinstance(v, int) and v > 0:
                return v
    name = ""
    if isinstance(roofline.get("shape"), str):
        name = roofline["shape"]
    elif card is not None:
        name = str(card.name if hasattr(card, "name") else card)
    if name:
        low = name.lower()
        mm = _re.search(r"(?:^|[-_])m(\d+)(?:$|[-_])", low)
        if mm:
            return int(mm.group(1))
        mm = _re.search(r"(?:^|[-_])(\d{2,5})(?:$|[-_])", low)
        if mm:
            return int(mm.group(1))
        mm = _re.search(r"prefill-(\d+)k", low)
        if mm:
            return int(mm.group(1)) * 1024
    return None

#: 海光 DCU 的标识（P2 传统 Tiling 搜索在这类卡上近死路 → 快速穿越）
HYGON_TOKENS = ("gfx938", "gfx946", "hcu", "hygon", "dcu", "bw1101", "bw200")

# ══════════════════════════════════════════════════════════════════
# 传统优化手段阶梯（机器可读）
# ══════════════════════════════════════════════════════════════════
STAGES = {
    "P0": {
        "title": "宏观决策与降维打击（不写或写最少代码）",
        "goal": "利用现有资源解决 80% 的通用问题",
        "actions": [
            {
                "id": "P0.lib",
                "name": "更换/调用成熟库",
                "how": "直接调用 rocBLAS / rocDNN / CUTLASS / 厂商优化算子",
                "applies": "任何通用算子（GEMM、Conv、基础 Norm）",
                "stop": "库性能达 Roofline 理论值 **≥90%** → 直接结束任务",
                "judge": "lib_perf / theoretical_limit >= LIB_CEILING",
            },
            {
                "id": "P0.gap-decompose",
                "name": "Roofline Gap 深度分解",
                "how": "分解是 L1/L2 cache 容量、HBM 带宽、还是 ALU/TC 算力受限",
                "applies": "所有未达标算子",
                "stop": "HBM 带宽实测 > **85%** 或 TC 算力实测 > **75%** → 宣告触顶",
                "judge": "bw_util > BW_CEILING or compute_util > COMPUTE_CEILING",
            },
            {
                "id": "P0.compiler",
                "name": "编译器选项调优",
                "how": "`-O3`、`--use_fast_math`、`-march` 类架构指令集",
                "applies": "未开启最高优化的初始代码",
                "stop": "开启后提升 < **5%** → 关闭并跳过",
                "judge": "delta < 0.05",
            },
            {
                "id": "P0.precision",
                "name": "精度降级",
                "how": "FP32 → BF16/FP16/FP8（保留 fp32 累加）",
                "applies": "Compute Bound 且业务精度容忍",
                "stop": "精度损失超出业务阈值（contract 容差 / 压力档退化）",
                "judge": "acc 超契约容差",
            },
        ],
    },
    "P1": {
        "title": "数据流与融合级（主攻 Memory Bound）",
        "goal": "减少传统 Kernel 的物化与启动开销",
        "actions": [
            {
                "id": "P1.fusion",
                "name": "基础算子融合",
                "how": "连续 element-wise（Add+ReLU）、reduce（Softmax）融进一个 kernel",
                "applies": "连续访存受限算子、中间张量较大",
                "stop": "中间张量已无需落盘，HBM 读写达理论最低值",
                "judge": "HBM 字节数达理论下限",
            },
            {
                "id": "P1.no-intermediate-writeback",
                "name": "消除中间张量写回",
                "how": "避免 kernel 外分配临时显存，全程寄存器/LDS 流转",
                "applies": "存在大量临时变量的计算流",
                "stop": "显存分配与读写开销无法再压缩",
                "judge": "临时张量数 == 0 且字节数不再降",
            },
            {
                "id": "P1.no-launch-overhead",
                "name": "消除 Launch 开销",
                "how": "合并连续小 kernel，或用 CUDA Graph 类技术降启动延迟",
                "applies": "微小算子过多导致的 structure bound",
                "stop": "单 kernel 耗时已远大于 launch 耗时",
                "judge": "launch_time / kernel_time < 阈值",
            },
        ],
    },
    "P2": {
        "title": "访存与并行度微调（主攻 Latency Bound）",
        "goal": "把访存效率与并行度调到硬件上限",
        "hygon_warning": "⚠️ 本卡（海光 DCU）P2 已近死路：快速穿越，不要在 LDS 切块上死磕",
        "actions": [
            {
                "id": "P2.coalesced",
                "name": "访存合并与对齐",
                "how": "修复 uncoalesced access，确保 wavefront(64 threads) 读连续内存",
                "applies": "HBM 带宽远低于 Roofline、cache 命中率低",
                "stop": "HBM 带宽利用率达 **85%** 以上",
                "judge": "bw_util >= BW_CEILING",
            },
            {
                "id": "P2.bank-conflict",
                "name": "消除 Bank Conflict",
                "how": "Padding / memory swizzling 解决 LDS 读写冲突",
                "applies": "LDS 读写拖慢整体执行",
                "stop": "冲突为 0，或 LDS 带宽打满（>90%）",
                "judge": "lds_conflict == 0",
            },
            {
                "id": "P2.tiling",
                "name": "Tiling / 双缓冲",
                "how": "LDS 切块 + prefetch 掩盖访存延迟",
                "applies": "计算密集、需要高度数据复用",
                "stop": "**海光卡易触顶**：tile size 调整后性能波动极小 → 立即停止搜索",
                "judge": "tile_sweep_spread < TILE_SWEEP_FLAT",
                "hygon_skip": True,     # 海光卡上这招默认跳过/快速穿越
            },
            {
                "id": "P2.occupancy",
                "name": "调整 Occupancy",
                "how": "调 block/thread 尺寸，或 `__launch_bounds__` 限制寄存器提高并发",
                "applies": "延迟未被掩盖、SM 空闲",
                "stop": "延迟已完全掩盖，occupancy 满足隐藏延迟最低要求",
                "judge": "resident_cta >= 所需隐藏延迟的 CTA 数",
            },
        ],
    },
    "P3": {
        "title": "指令与架构级榨取（主攻 Compute Bound）",
        "goal": "压榨 DCU (CDNA) 硬件单元，需要深入 HIP/底层代码",
        "actions": [
            {
                "id": "P3.mfma",
                "name": "使用矩阵计算单元",
                "how": "强制生成调用 MFMA / WMMA 指令的代码",
                "applies": "稠密矩阵乘（GEMM），算力未跑满",
                "stop": "Tensor Core (MFMA) 算力利用率 > **75%**",
                "judge": "compute_util > COMPUTE_CEILING",
            },
            {
                "id": "P3.warp-shuffle",
                "name": "Warp 级原语通信",
                "how": "`__shfl_sync` 替代 shared memory 做线程间小数据交换",
                "applies": "频繁线程间小数据交互、LDS 压力大",
                "stop": "指令发射率满载、无 stall",
                "judge": "issue_rate 满载且 stall 低",
            },
            {
                "id": "P3.vectorize",
                "name": "向量化与指令级微操",
                "how": "`float4`/`half2` 向量化；`#pragma unroll`；inline PTX/HIP 汇编",
                "applies": "指令依赖等待、流水线气泡多",
                "stop": "流水线 stall 比例 < **5%**，或 ALU 利用率 > **80%**",
                "judge": "stall < 0.05 or alu_util > 0.80",
            },
            {
                "id": "P3.software-pipeline",
                "name": "软件流水线",
                "how": "手动重排指令顺序，实现 load/compute/store 的指令级重叠",
                "applies": "计算逻辑复杂、编译器自动调度失效",
                "stop": "流水线已满，硬件调度器榨不出更多",
                "judge": "waitcnt 深度已满",
            },
        ],
    },
}

STAGE_ORDER = ("P0", "P1", "P2", "P3", "P4")


# ══════════════════════════════════════════════════════════════════
# 数据读取
# ══════════════════════════════════════════════════════════════════
def _load_roofline(card) -> dict:
    p = Path(str(card)) / "roofline.json"
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_floor(card) -> dict:
    """读 floor 侧的达成率（`floor.py` 的产物，若有）。"""
    card = Path(str(card))
    for rel in ("floor.json", "runs/floor/floor.json"):
        p = card / rel
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    return d
            except (OSError, ValueError):
                pass
    return {}


def _is_hygon(roofline: dict, card) -> bool:
    """判断是不是海光 DCU（P2 tile 搜索近死路）。只认明确标识，不猜。"""
    blob = " ".join(str(roofline.get(k) or "") for k in
                    ("arch", "target", "device", "env")).lower()
    blob += " " + (json.dumps(roofline.get("pmc_crosscheck") or {},
                              ensure_ascii=False).lower())
    blob += " " + str(card).lower()
    return any(t in blob for t in HYGON_TOKENS)


# ══════════════════════════════════════════════════════════════════
# 利用率（判据）
# ══════════════════════════════════════════════════════════════════
def _achievable_quality(src) -> str:
    """achievable 分母的证据质量：`authoritative` / `lower_bound` / `unknown`。

    ## 为什么（真臂 attempt-27 实测，2026-12-05 08:44）

    该轮 roofline 把 achievable_tf 写成 **131.3 TF**，来源是
    「torch matmul `[diag]` 0.0654ms」—— 这是**未调优实现**测出的**下界**，
    而卡片 `roofline_inputs.json` 记录的权威值是 **213.9 TF**
    （同形状 dense graph replay 实测可达，`same_shape_measured`）。
    用下界当分母 → 93.47/131.3 = 71.2% ≥ 70% → **过早判 met**（业主同日自己
    提交「还有约 3 倍空间」，与此矛盾）。仓库纪律：分母要用**高质量实现**实测，
    不能挑一个更低的下界把达成率做高。
    """
    t = str(src or "").lower()
    if not t:
        return "unknown"
    if any(k in t for k in ("[diag]", "diagnostic", "torch matmul",
                            "torch.matmul", "未调优", "lower bound", "下界")):
        return "lower_bound"
    if any(k in t for k in ("hipblaslt", "graph replay", "opt-report",
                            "vendor", "same_shape_measured", "同形状")):
        return "authoritative"
    return "unknown"


def _inputs_achievable(card_dir) -> dict:
    """读 `<卡>/roofline_inputs.json` 的 achievable_tf（权威同形状实测可达）。"""
    try:
        p = Path(str(card_dir)) / "roofline_inputs.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        kw = d.get("kwargs") or {}
        v = kw.get("achievable_tf")
        if isinstance(v, (int, float)) and float(v) > 0:
            return {"tf": float(v),
                    "source": str(kw.get("achievable_source") or ""),
                    "basis": str(kw.get("achievable_basis") or "")}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def achievable_reference(roof: dict, card_dir=None) -> dict:
    """达成率 / `compute_util` 的**同形状可达分母**（schema 兼容，单一真源）。

    ## 为什么（2026-12-05 真臂 attempt-19 实测：误判物理触顶）

    roofline schema 演进：
      · **旧卡**：`achievable_tf` = 同形状实测可达（本卡 213.9）；
      · **新卡**（derive 改判后）：`achievable_tf` = **同结构**实测上限
        （本卡 90.0 = ceiling.occupancy_bound_tf），另给
        `achievable_tf_dense_reference` = 同形状 dense 实测可达（213.9）。
    旧消费方仍拿 `achievable_tf` 当分母 → `compute_util = 89.67/90 = 99.6%`
    → `at_physical_ceiling` 判「物理触顶」→ **整卡停止优化**（真实 Claude
    因此没跑 P0）。

    返回 `{tf, basis, structure_ceiling_tf}`：
      · 有 `achievable_tf_dense_reference` → 用它（basis=…dense_reference）；
      · 否则用 `achievable_tf`（旧卡兼容）；
      · 都没有 → `tf=None`（不猜）。
    """
    r = roof if isinstance(roof, dict) else {}
    ref = r.get("achievable_tf_dense_reference")
    try:
        if ref is not None and float(ref) > 0:
            return {"tf": float(ref),
                    "basis": "achievable_tf_dense_reference",
                    "quality": _achievable_quality(
                        r.get("achievable_source") or r.get("achievable_tf_basis")),
                    "structure_ceiling_tf": _num_or_none(r.get("achievable_tf"))}
    except (TypeError, ValueError):
        pass
    a = r.get("achievable_tf")
    try:
        if a is not None and float(a) > 0:
            quality = _achievable_quality(r.get("achievable_source")
                                          or r.get("achievable_tf_basis"))
            # 下界分母 → 优先用卡片 roofline_inputs 的权威同形状可达
            if quality != "authoritative" and card_dir:
                inp = _inputs_achievable(card_dir)
                if inp and inp.get("tf"):
                    iq = _achievable_quality(inp.get("source") or inp.get("basis"))
                    if iq == "authoritative" or quality == "lower_bound":
                        return {"tf": float(inp["tf"]),
                                "basis": "roofline_inputs.achievable_tf"
                                         "（roofline 分母=%s，拒用）" % quality,
                                "quality": iq if iq != "unknown" else "authoritative",
                                "structure_ceiling_tf": _num_or_none(a)}
            return {"tf": float(a), "basis": "achievable_tf",
                    "quality": quality, "structure_ceiling_tf": None}
    except (TypeError, ValueError):
        pass
    return {"tf": None, "basis": None, "quality": "unknown",
            "structure_ceiling_tf": None}


def _num_or_none(x):
    try:
        return float(x) if x is not None else None
    except (TypeError, ValueError):
        return None


def utilizations(roofline: dict, card_dir=None) -> dict:
    """算 HBM 带宽利用率与算力利用率。**算不出来就标 unknown，不猜。**

    返回 `{compute_util, bw_util, source, unknown}`：
      · compute_util = achieved_tf / achievable_tf（roofline）
      · bw_util      = bw_gbs / peak_bw_gbs（roofline 或 floor）
    """
    out = {"compute_util": None, "bw_util": None, "source": [], "unknown": []}

    a = roofline.get("achieved_tf")
    _ref = achievable_reference(roofline, card_dir=card_dir)
    b = _ref["tf"]
    try:
        if a is not None and b:
            out["compute_util"] = float(a) / float(b)
            out["source"].append("roofline.achieved_tf/%s" % _ref["basis"])
        else:
            out["unknown"].append("compute_util（roofline 缺 achieved/achievable）")
    except (TypeError, ZeroDivisionError):
        out["unknown"].append("compute_util（字段类型异常）")

    bw = roofline.get("bw_gbs") or roofline.get("achieved_bw_gbs")
    peak = (roofline.get("peak_bw_gbs") or roofline.get("theoretical_bw_gbs")
            or (roofline.get("ceiling") or {}).get("peak_bw_gbs"))
    try:
        if bw is not None and peak:
            out["bw_util"] = float(bw) / float(peak)
            out["source"].append("roofline.bw_gbs/peak_bw_gbs")
        else:
            out["unknown"].append("bw_util（roofline 缺 bw_gbs/peak_bw_gbs）")
    except (TypeError, ZeroDivisionError):
        out["unknown"].append("bw_util（字段类型异常）")
    return out


def at_physical_ceiling(roofline: dict, m=None) -> tuple:
    """物理极限检查：命中任一 → 宣告触顶、停止调优。返回 `(bool, reason)`。

    这是业主口径的**硬止损**：
      · HBM 带宽实测 > **按 M 分档的阈值**（M=1→95%，M≥160→70%）
      · TC 算力实测 > 75%
    两者都算不出来 → 不判触顶（不猜），但会写进 `unknown` 提示先补数据。
    """
    u = utilizations(roofline)
    _m = m if m is not None else parse_m({}, roofline)
    bw_lim = bw_ceiling_for_m(_m)
    reasons = []
    if u["bw_util"] is not None and u["bw_util"] > bw_lim:
        reasons.append("HBM 带宽利用率 %.1f%% > %.1f%%（M=%s 档）"
                       % (u["bw_util"] * 100, bw_lim * 100,
                          _m if _m is not None else "未知"))
    if u["compute_util"] is not None and u["compute_util"] > _COMPUTE_CEILING:
        reasons.append("算力利用率 %.1f%% > %.1f%%"
                       % (u["compute_util"] * 100, _COMPUTE_CEILING * 100))
    if reasons:
        return True, "已达传统物理极限（%s）—— 停止调优" % "；".join(reasons)
    return False, ""


# ══════════════════════════════════════════════════════════════════
# 阶段推荐
# ══════════════════════════════════════════════════════════════════
def recommend_stage(card, *, lib_perf=None, theoretical_limit=None) -> dict:
    """按 Roofline 画像推荐当前该做哪一层、该做哪些动作、什么条件下必须停。

    返回：
    ```
    {"stage": "P0..P3"|"stop", "reason": str, "actions": [...],
     "skip": [...], "ceiling": bool, "unknown": [...], "hygon": bool}
    ```
    """
    card = Path(str(card))
    roof = _load_roofline(card)
    u = utilizations(roof)
    _m = parse_m({}, roof, card)
    hygon = _is_hygon(roof, card)
    res = {"stage": "P0", "reason": "", "actions": [], "skip": [],
           "ceiling": False, "unknown": list(u["unknown"]), "hygon": hygon,
           "util": u, "m": _m, "bw_ceiling": bw_ceiling_for_m(_m)}

    # ① 物理极限：命中即停（硬止损）
    hit, why = at_physical_ceiling(roof, m=_m)
    if hit:
        res.update(stage="stop", reason=why, ceiling=True)
        return res

    # ② 库是否已达理论 90%
    try:
        if lib_perf is not None and theoretical_limit:
            ratio = float(lib_perf) / float(theoretical_limit)
            if ratio >= LIB_CEILING:
                res.update(stage="stop", ceiling=True,
                           reason="库性能已达理论极限 %.1f%%（≥%.0f%%）"
                                  % (ratio * 100, LIB_CEILING * 100))
                return res
    except (TypeError, ZeroDivisionError):
        res["unknown"].append("lib_util（lib_perf/theoretical_limit 不可用）")

    bound = str(roof.get("bound") or "").lower()
    layer = str(roof.get("layer") or "").lower()

    # ③ 按 bound 选层
    if bound == "memory":
        res["stage"] = "P1"
        res["reason"] = "memory bound：先做数据流融合（P1），再看访存微调（P2）"
        res["actions"] = STAGES["P1"]["actions"] + STAGES["P2"]["actions"]
    elif bound == "compute":
        res["stage"] = "P3"
        res["reason"] = "compute bound：直接进 P3 榨指令/矩阵单元"
        res["actions"] = STAGES["P3"]["actions"]
    elif bound == "mixed":
        # 混合：先 P1（省流量），再按 compute/memory 分支
        res["stage"] = "P1"
        res["reason"] = "mixed bound：先 P1 降流量，再按新的 roofline 决定 P2/P3"
        res["actions"] = STAGES["P1"]["actions"]
    else:
        res["stage"] = "P0"
        res["reason"] = "瓶颈画像未知（roofline 缺 bound）—— 先 P0 做 gap 分解"
        res["actions"] = STAGES["P0"]["actions"]

    # ④ 海光特化：P2 的 tiling 搜索近死路 → 跳过，只保留 coalesced/bank-conflict
    if hygon:
        res["skip"] = ["P2.tiling"]
        res["actions"] = [a for a in res["actions"]
                          if a.get("id") not in ("P2.tiling",)]
        res["reason"] += "；海光 DCU：P2 的 Tiling 搜索近死路，已跳过（快速穿越 P2）"

    # ⑤ 命中止损的动作从列表里剔掉（条件已满足就别做）
    kept = []
    for a in res["actions"]:
        j = str(a.get("judge") or "")
        if "bw_util >=" in j and u["bw_util"] is not None \
                and u["bw_util"] >= bw_ceiling_for_m(_m):
            res["skip"].append(a["id"])
            continue
        if "compute_util >" in j and u["compute_util"] is not None \
                and u["compute_util"] > _COMPUTE_CEILING:
            res["skip"].append(a["id"])
            continue
        kept.append(a)
    res["actions"] = kept
    return res


def traditional_plan(card, *, lib_perf=None, theoretical_limit=None) -> dict:
    """业主给的纯传统自动化伪代码的落地版。

    顺序：物理极限 → P0 库 → P1 融合 → P2 访存（海光跳过 tiling）→ P3 指令。
    """
    card = Path(str(card))
    roof = _load_roofline(card)
    rec = recommend_stage(card, lib_perf=lib_perf,
                          theoretical_limit=theoretical_limit)
    steps = []
    for a in rec["actions"]:
        steps.append({
            "id": a.get("id"),
            "do": a.get("how"),
            "stop_when": a.get("stop"),
        })
    return {
        "card": card.name,
        "stage": rec["stage"],
        "reason": rec["reason"],
        "ceiling": rec["ceiling"],
        "hygon": rec["hygon"],
        "skipped": rec["skip"],
        "unknown": rec["unknown"],
        "util": rec["util"],
        "steps": steps,
    }


# ══════════════════════════════════════════════════════════════════
# 与 escalation / nextstep 的接口
# ══════════════════════════════════════════════════════════════════
def ceiling_blocks_escalation(card) -> tuple:
    """物理触顶时**不该再晋级 P 层**（再往上也是白费）。

    返回 `(blocked, reason)`。这是 `escalation.required_level()` 的输入之一：
    触顶 → 不该逼 agent 去试更高层，而应该收尾（stop/sediment）。
    """
    card = Path(str(card))
    roof = _load_roofline(card)
    hit, why = at_physical_ceiling(roof, m=parse_m({}, roof, card))
    if not hit:
        return False, ""
    return True, why + " ⇒ 不应再晋级 P 层（应收尾：交付 / 沉淀 / stop）"
