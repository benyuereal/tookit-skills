#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""perf_targets —— 每张卡的**性能目标**（由 roofline 推导，不是拍脑袋）。

## 为什么要有这个模块（一次真实失败的复盘）

2026-12-04，Claude 臂在真卡 `op-moe-layer-l1` 上跑了一整轮：2400 秒预算只用了
1232 秒，76 轮对话只落 2 条实测，最终 **0.16272 ms（基线 −11.95%）** 就宣告
「交付完成」。而同一份 `roofline.json` 上白纸黑字写着：

    achieved_tf = 89.67      同形状实测可达 achievable_tf = 213.9   → 只到 41.9%
    gaps        = {compute: 0.5808, memory: 0.8089, latency: 0.0093}
    ceiling     = cta_per_cu_bound, max_tf_at_current_grid = 90.0

也就是说：**它把 41.9% 抬到约 47% 就宣布胜利了**，而引擎的 `next` 也同意了 ——
因为 `nextstep` 的「收工」判据只有「12 类产物链齐了 + roofline 比冠军记录新」，
**从来没有判过「性能够不够」**。判据缺一层，agent 就会在最便宜的地方停下。

本模块补的就是这一层：把「达标线」从**该卡已有的数据**里推出来，
再由 `nextstep` 拿它当「能不能收工」的硬判据（见 `nextstep._perf_gate` /
`_perf_gate_plan`，行为锁在 `tests/test_perf_stop_gate.py`）。

## 目标从哪来（全部机器可核，一处也不猜）

| 目标 | actual 取自 | target 取自 | 计入门禁 |
|---|---|---|---|
| `bw_util` | `roofline.bw_gbs / peak_bw_gbs`；退而用 `contract.floor.peak` 当峰值；再退用 `gap_evidence.memory` 的 PMC 读带宽（**下界**）| `opt_matrix.bw_ceiling_for_m(M)`（M=1→95% … M≥160→70%，档间线性插值）| 只在 actual **不是下界**时计（下界证明不了"未达标"）|
| `compute_util` | `achieved_tf / peak_tf`（硬件峰值）| `opt_matrix._COMPUTE_CEILING`（业主口径 75%）| 只在有硬件峰值 `peak_tf` 时计 |
| `achieved_ratio` | `achieved_tf / achievable_tf`（同形状实测可达）| `ACHIEVED_RATIO_TARGET` = 0.70 | ✅ 主判据 |
| `latency_tail` | `gaps.latency`（尾部/固定开销 stall 占比）| `LATENCY_TAIL_MAX` = 0.10 | ❌ 只报告 |

**为什么 `compute_util` 有时不计入门禁**：本仓 roofline 的 `compute_util` 定义就是
`achieved_tf / achievable_tf`（同形状可达口径）—— 与 `achieved_ratio` 是**同一个数**。
两个阈值卡同一个数会把「一项不达标」算成「两项」，是虚报。所以：
`peak_tf` 在（真·硬件峰值）→ 两条分开算；`peak_tf` 不在 → 算力只显示、由达成率代表。

**为什么 `latency_tail` 不计入门禁**：`roofline.json` 自己写着
`gaps.gap_note` = 「只用于排序，**不用于宣布 bound / near_peak**；三轴都小也不许
early-stop」。把卡里明示"advisory，不是判据"的字段抬成停收工判据，就是**违背卡片
自己的数据契约**。所以它只在首屏显示，不参与 `stop` 判定。

## 判据纪律

1. 推不出来 → `unknown` + **写明缺哪个字段**（`unknown` 列表），绝不猜一个数；
2. 所有判据都不可解 → `verdict=unknown` → **不许拿未知当"未达标"卡死流程**
   （那会把缺数据的卡永久锁在 `next` 里），也**不许当"达标"**（文案写明）；
3. 物理触顶（`opt_matrix.at_physical_ceiling`）优先级最高：触顶即可停；
4. 容差 `TOL`=0.5pt：实测噪声内的差距不算未达标，否则门禁会抖。

**判据只有一份**：阈值/分档全部来自 `opt_matrix`（`bw_ceiling_for_m`、
`_COMPUTE_CEILING`、`at_physical_ceiling`），本模块不另立一套。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Plugins/ops
sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from _loader import load_module as _load_module  # noqa: E402

#: 四个目标的规范名（顺序 = 首屏显示顺序 = 报告表顺序）。
TARGET_KEYS = ("bw_util", "compute_util", "achieved_ratio", "latency_tail")

#: 判定容差（比例，0.005 = 0.5pt）。实测噪声内的差距不算未达标 ——
#: 否则同一份数据在噪声边界上会来回翻判，agent 会看到「差 0.1pt」这种废话。
TOL = 0.005

#: `achieved_tf / achievable_tf` 的目标：离**同形状实测可达**还差 30% 以内。
#: 分母是 achievable_tf（同形状实测可达，不是型号标称峰值），所以这个数
#: 对 memory/compute/mixed 各类 bound 都可比。
ACHIEVED_RATIO_TARGET = 0.70

#: 尾部/固定开销（launch、prologue/epilogue、stall）占比上限。
LATENCY_TAIL_MAX = 0.10

_METRIC_LABEL = {
    "bw_util": "带宽",
    "compute_util": "算力",
    "achieved_ratio": "达成率",
    "latency_tail": "尾部",
}


# ══════════════════════════════════════════════════════════════════
# 读数据（读不到一律返回空，不抛）
# ══════════════════════════════════════════════════════════════════
def _opt_matrix():
    """`engine/opt_matrix.py`（阈值与触顶判定的**唯一**来源）。"""
    try:
        return _load_module("_ops_engine_opt_matrix",
                            Path(__file__).resolve().parent / "opt_matrix.py")
    except Exception:                                        # noqa: BLE001
        return None


def _read_json(p) -> dict:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_yaml(p) -> dict:
    p = Path(p)
    if not p.is_file():
        return {}
    try:
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return {}
    return d if isinstance(d, dict) else {}


def _leb_bw_from_ledger(card: Path, roof: dict) -> tuple:
    """从账本最新**可 claim** 记录算实测带宽。返回 `(bw_gbs|None, source)`。

    为什么要这一步：`derive.py` 是静态模型，它写的 `achieved_gbs` 等于
    `bytes_total / predicted_us` —— 拿它当达成率的分子是循环论证
    （分子的分母都是模型自己猜的）。真正的实测在 `runs/loop/*.jsonl`
    的 `cand_ms` 里。

    口径**只认 event_isolated / event_batched / end_to_end**（与
    `scripts/tools/measure_mode.py::claimable` 同源），back-to-back 不算 ——
    那口径的 kernel 会重叠，比值系统性偏乐观。

    字节数取 roofline 的 `bytes_denominator_mb`（模型算的**分母**，
    同一形状同一个数，与谁跑得快无关，所以不构成循环论证）。
    """
    # 字节分母：顶层 `bytes_denominator_mb` 优先；老 roofline 只把
    # `bytes_total`（单位 B）放在 `result` 里 —— 两种都认。
    mb = _f(roof.get("bytes_denominator_mb"))
    if not mb:
        _bt = _f((roof.get("result") or {}).get("bytes_total"))
        if _bt:
            mb = _bt / 1e6
    if not mb:
        _bt = _f(roof.get("bytes"))          # reduce-lastdim 等模型用裸名
        if _bt:
            mb = _bt / 1e6
    if not mb:
        _kv = _f((roof.get("result") or {}).get("kv_mb"))   # sparse-mla 用 kv_mb
        if _kv:
            mb = _kv
    if not mb:
        return None, ""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tools import measure_mode as _mm                     # 口径判定唯一真源
    except Exception:                                  # noqa: BLE001
        _mm = None
    # 账本路径：优先 .artifacts（当前布局），退回卡内 runs/loop（旧布局）
    cands = []
    try:
        import loop as _loop                           # 复用 db_dir 的单点定义
        cands.append(Path(str(_loop.db_dir(card))))
    except Exception:                                  # noqa: BLE001
        pass
    cands.append(card / "runs" / "loop")
    best = None
    for d in cands:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.jsonl")):
            try:
                for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(r, dict) or r.get("cand_ms") is None:
                        continue
                    if not r.get("acc_ok") or not r.get("significant"):
                        continue                    # 没验过精度的数不能当实测
                    if _mm is not None and not _mm.claimable(
                            str(r.get("measure_mode") or "")):
                        continue
                    ms = float(r["cand_ms"])
                    if ms > 0 and (best is None or ms < best):
                        best = ms
            except OSError:
                continue
        if best is not None:
            break
    if best is None:
        # 账本没有可 claim 记录时，退到 roofline 自己记的**实测墙钟**
        # （`t_actual_us`，由 pmc_tools / derive --actual 写入，是量出来的不是算的）。
        _ta = _f(roof.get("t_actual_us"))
        if _ta and _ta > 0:
            return (float(mb) / (float(_ta) / 1000.0)), \
                   "roofline.t_actual_us（PB 实测墙钟）"
        return None, ""
    # bytes_denominator_mb 是 MB；GB/s = MB / ms × 1e-3 的倒数关系：
    #   ms → s: /1000；MB → GB: /1000 ⇒ GB/s = mb / ms
    return (float(mb) / float(best)), "账本实测（bytes_denominator_mb / cand_ms）"


#: 硬件卡目录（per-host 数据，**不入库**；由 `op-roofline/tools/hw_card.py` 生成）。
HW_DIR = (Path(__file__).resolve().parents[1] / "skills" / "op-roofline"
          / "hardware")


def hardware_context(base=None) -> dict:
    """本机硬件卡（`op-roofline/hardware/*.json`）→ 精简上下文；读不到返回 {}。

    ## 为什么（2026-12-05 的真冲突）

    同一天出现过三个「bf16 峰值」：constants 279（1.35 GHz 实测）、由 fp8 560÷2
    推的 280（被标成 nominal）、业主口径「300 多」。根因：常数手抄、**没记时钟档**。
    硬件卡由 `skills/op-roofline/tools/hw_card.py` 从本机读出（sclk、峰值档、
    推导 nominal、实测 achievable、冲突并列），这里只取来当**上下文展示**。

    **不改判据**：达成率仍用 achievable 口径；`nominal` 只用来回答「离硬件上限多远」。
    """
    import glob as _glob
    base = Path(base) if base is not None else HW_DIR
    try:
        files = sorted(_glob.glob(str(base / "*.json")),
                       key=lambda p: Path(p).stat().st_mtime, reverse=True)
    except OSError:
        return {}
    for p in files:
        try:
            d = _read_json(p)
        except Exception:                                # noqa: BLE001
            continue
        if isinstance(d, dict) and d.get("kind") == "hardware_card":
            c = d.get("compute_tiers") or {}
            return {
                "card_file": str(Path(p).name),
                "device": d.get("device") or {},
                "clock": d.get("clock") or {},
                "nominal_tf": (c.get("nominal_matrix_peak") or {}).get("tf"),
                "nominal_clock_ghz": (c.get("nominal_matrix_peak") or {}).get(
                    "at_clock_ghz"),
                "at_current_tf": (c.get("at_current_clock") or {}).get("tf"),
                "achievable_tf": (c.get("achievable_measured") or {}).get("tf"),
                "achievable_clock_ghz": (c.get("achievable_measured") or {}).get(
                    "at_clock_ghz"),
                "conflicts": d.get("conflicts") or [],
            }
    return {}


def _f(x):
    """转 float；None/bool/非数/NaN/inf → None（**不把坏值当 0**）。"""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def _pick_shape(shapes: dict, roof: dict) -> tuple:
    """选 roofline 描述的那一档 shapes.yaml。

    · `roofline.shape` 命中 → 用它（**唯一无歧义**的选法）；
    · 只有单档 → 用它；
    · 多档 + roofline 没写形状名 → 返回 `("", {})`：**不猜**（M 未知 → 带宽目标 unknown）。
    """
    name = roof.get("shape")
    name = name if isinstance(name, str) else ""
    if name and name in shapes:
        return name, (shapes[name] if isinstance(shapes[name], dict) else {})
    if len(shapes) == 1:
        k = next(iter(shapes))
        return k, (shapes[k] if isinstance(shapes[k], dict) else {})
    return "", {}


# ══════════════════════════════════════════════════════════════════
# 每个目标的 actual
# ══════════════════════════════════════════════════════════════════
def _ledger_best_us(card):
    """账本里最快的一条**可 claim** 实测耗时（µs）。取不到返回 None。

    与 `_leb_bw_from_ledger` 同一套筛选（acc_ok / significant / 口径可 claim），
    只是返回耗时而不是带宽 —— 算力达成率用的是同一个「最快的有效测量」。
    """
    best = None
    card = Path(str(card))
    cands = []
    try:
        import loop as _loop
        cands.append(Path(str(_loop.db_dir(card))))
    except Exception:                                  # noqa: BLE001
        pass
    cands.append(card / "runs" / "loop")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tools import measure_mode as _mm
    except Exception:                                  # noqa: BLE001
        _mm = None
    for d in cands:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.jsonl")):
            try:
                for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(r, dict) or r.get("cand_ms") is None:
                        continue
                    if not r.get("acc_ok") or not r.get("significant"):
                        continue
                    if _mm is not None and not _mm.claimable(str(r.get("measure_mode") or "")):
                        continue
                    us = float(r["cand_ms"]) * 1000.0
                    if us > 0 and (best is None or us < best):
                        best = us
            except OSError:
                continue
        if best is not None:
            break
    return best


def _bw_actual(roof: dict, contract: dict, om, card=None) -> tuple:
    """`(actual, source, is_lower_bound, missing)`。

    取数优先级（越靠前越硬）：
      ① `opt_matrix.utilizations()` 能算出 → 顶层 `bw_gbs/peak_bw_gbs`（**硬值**）；
      ② 有实测带宽、峰值只在 `contract.floor.peak` → 用它（GB/s 才认，别的单位不认）；
      ③ PMC 口径 `gap_evidence.memory` 的读带宽 / stream_read_peak → **下界**
         （roofline 自己写明「只计读、不含写 ⇒ 是内存利用率的下界」）；
      ④ 都没有 → unknown + 缺哪个字段。
    """
    if om is not None:
        try:
            u = om.utilizations(roof) or {}
        except Exception:                                    # noqa: BLE001
            u = {}
        # ★ `opt_matrix.utilizations()` 只挡 TypeError/ZeroDivisionError，
        #   **NaN/inf 会原样返回**。拿 NaN 当 actual 会让 `met=False` 变成
        #   「未达标」——坏值不是测量值，必须降级成 unknown（`_f` 就干这个）。
        _ubw = _f(u.get("bw_util"))
        if _ubw is not None:
            return (float(_ubw),
                    "roofline.bw_gbs/peak_bw_gbs", False, "")

    bw = _f(roof.get("bw_gbs"))
    if bw is None:
        bw = _f(roof.get("achieved_bw_gbs"))
    # ★ 2026-12-05：roofline 没写实测时，**从账本最新可 claim 记录算**。
    # 原因：derive.py 是**静态模型**，它的 achieved_gbs 是预测值
    # （bytes/predicted_us），拿它当分子是循环论证。真正的实测在
    # runs/loop/*.jsonl 的 cand_ms 里，而此前没人去取 ⇒ 四张卡的
    # perf gate 全部 status=unknown ⇒ 一律放行收工
    # （实测 op-silu-mul 只到 R2W1 的 52.6% 就被判"可以收工"）。
    _src_bw = ""
    if bw is None and card is not None:
        bw, _src_bw = _leb_bw_from_ledger(Path(str(card)), roof)
    floor = contract.get("floor") if isinstance(contract, dict) else {}
    floor = floor if isinstance(floor, dict) else {}
    peak = _f(floor.get("peak"))
    if bw is not None and peak:
        unit = str(floor.get("unit") or "").upper().replace(" ", "")
        if unit and "GB/S" not in unit:
            return (None, "", False,
                    "contract.floor.peak 单位不是 GB/s（%r）" % floor.get("unit"))
        return (bw / peak,
                (_src_bw or "roofline.bw_gbs") + "/contract.floor.peak（%s）"
                % (floor.get("peak_source") or "contract"),
                False, "")

    ge = roof.get("gap_evidence") or {}
    ge = ge.get("memory") if isinstance(ge, dict) else {}
    ge = ge if isinstance(ge, dict) else {}
    rb = _f((ge.get("measured") or {}).get("read_gbs"))
    rp = _f((ge.get("denominator") or {}).get("gbps"))
    if rb is not None and rp:
        return (rb / rp,
                "roofline.gap_evidence.memory（PMC 只计读，不含写）",
                True, "")

    return (None, "", False,
            "roofline 拿不到可用的 bw_gbs/peak_bw_gbs（缺或非数），"
            "且没有 gap_evidence.memory 的读带宽"
            "（contract.floor.peak=%s）" % (floor.get("peak") or "缺"))


def _ceiling_tf(roof: dict) -> tuple:
    """`(max_tf_at_current_grid, kind, upgrade_path, note)` —— 当前**结构**上限。"""
    c = roof.get("ceiling")
    c = c if isinstance(c, dict) else {}
    return (_f(c.get("max_tf_at_current_grid")), str(c.get("kind") or ""),
            str(c.get("upgrade_path") or ""), str(c.get("note") or ""))


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════
def evaluate(card) -> dict:
    """推导这张卡的性能目标并给出达标判定。

    返回 dict（**所有字段都给，缺的就是 None/空**）：

        status      ok | partial | unknown     推导完整度
        bound / binding / m / shape      画像（来自 roofline / shapes.yaml）
        targets     {bw_util, compute_util, achieved_ratio, latency_tail} → float|None
        actual      同名 actual → float|None
        metrics     逐项明细（label/actual/target/met/delta/source/blocks/…）
        met / short / unknown_metrics     三组 key
        verdict     met | short | ceiling | unknown
        ceiling     {hit, why}
        unknown     [「缺什么」的人话]
        note        一句话结论
    """
    card = Path(str(card))
    om = _opt_matrix()
    roof = _read_json(card / "roofline.json")
    contract = _read_yaml(card / "contract.yaml")
    shapes = _read_yaml(card / "shapes.yaml")
    shape_name, shape_entry = _pick_shape(shapes, roof)

    # ---- M（带宽目标的分档依据）------------------------------------
    m = None
    if om is not None:
        try:
            m = om.parse_m(shape_entry, roof, card)
        except Exception:                                    # noqa: BLE001
            m = None

    unknown = []
    if om is None:
        unknown.append("opt_matrix 不可用 → 拿不到带宽分档阈值与算力上限")
    bw_target = None
    if m is not None and om is not None:
        try:
            bw_target = float(om.bw_ceiling_for_m(m))
        except Exception:                                    # noqa: BLE001
            bw_target = None
    if m is None:
        # ★ 不给「最保守的 95%」当目标：那是 `at_physical_ceiling` 的止损口径
        #   （宁可判不出触顶，也不轻易宣布），**不是**「该达到多少」的目标。
        #   目标推不出来就明说，不许拿一个兜底常数糊过去。
        unknown.append("shapes.yaml/roofline 解析不出 M（opt_matrix.parse_m → None）"
                       "⇒ 带宽目标没有分档依据")
    compute_target = None
    if om is not None:
        compute_target = _f(getattr(om, "_COMPUTE_CEILING", None))
    if compute_target is None:
        unknown.append("opt_matrix._COMPUTE_CEILING 取不到 ⇒ 算力目标没有依据")

    # ---- 逐项 actual ----------------------------------------------
    metrics = []

    bw_actual, bw_src, bw_lb, bw_miss = _bw_actual(roof, contract, om, card=card)
    # ★ 2026-12-05：**带宽只在它真的是瓶颈时才 blocking**。
    #
    # `bw_target` 是按 M 分档的经验阈值（M=32 → 85%），它假设「流式访存」。
    # 但 gather 型算子（稀疏 MLA）的内存地板只占实测的 32% —— 要求 85%
    # 等于要求「比内存地板还快 2.7 倍」，物理不可能。拿它不许收工，会让
    # 卡永远停不下来，且 agent 会去追一个不存在的东西（实测 op-flash-mla：
    # 内存地板 71.8µs、实测 225.3µs，85% 意味着 191.5µs < 地板）。
    #
    # 判据：**实测耗时接近内存地板（≤1.5×）** 时，带宽才可能挡路；
    # 远高于地板说明挡路的是别的东西（依赖链/发射），此时带宽只报告不拦。
    _mem_us = _f((roof.get("result") or {}).get("mem_us")) or \
        _f(roof.get("ceiling_us"))
    _acts_us = None
    try:
        _acts_us = _ledger_best_us(card) if card is not None else None
    except Exception:                                  # noqa: BLE001
        _acts_us = None
    _bw_blocks = bool(bw_actual is not None and not bw_lb)
    if _bw_blocks and _mem_us and _acts_us and _acts_us <= 1.5 * _mem_us:
        _bw_blocks = True          # 贴着内存地板 ⇒ 带宽确实是约束
    elif _bw_blocks and _mem_us and _acts_us:
        _bw_blocks = False         # 远高于地板 ⇒ 不是带宽的锅
    metrics.append(_metric(
        "bw_util", bw_actual, bw_target, "ge",
        source=bw_src + ("" if _bw_blocks else "（仅报告：实测远高于内存地板，带宽不是约束）"),
        blocks=_bw_blocks,
        lower_bound=bw_lb, unknown=bw_miss))

    a_tf = _f(roof.get("achieved_tf"))
    if a_tf is None:
        # 与 bw 同一条退路：roofline 是静态模型，`achieved_tf` 通常空着；
        # 真实达成率要用**账本实测耗时**去算（mmas × 8192 FLOP / 实测秒）。
        # 没有 mmas 的模型（matmul 等）给 `flops`，同样算法。
        _mm = _f((roof.get("result") or {}).get("mmas"))
        _fl = _f(roof.get("flops")) or _f((roof.get("result") or {}).get("flops"))
        _us = _ledger_best_us(card) if card is not None else None
        if _us:
            # FLOP/s → TFLOP/s 必须除 1e12（漏了会算出 1606 亿这种数）。
            _sec = _us / 1e6
            if _mm:
                a_tf = (_mm * 8192.0 / _sec) / 1e12
            elif _fl:
                a_tf = (_fl / _sec) / 1e12
    # 达成率分母：新 schema 用 `achievable_tf_dense_reference`（同形状 dense 可达），
    # 旧卡回退 `achievable_tf`；`achievable_tf` 本身只当「同结构上限」用。
    _ach_ref = {"tf": _f(roof.get("achievable_tf")), "basis": "achievable_tf",
                "structure_ceiling_tf": None}
    if om is not None and hasattr(om, "achievable_reference"):
        try:
            _ach_ref = om.achievable_reference(roof, card_dir=card) or _ach_ref
        except Exception:                                # noqa: BLE001
            pass
    ach_tf = _ach_ref.get("tf")
    peak_tf = _f(roof.get("peak_tf"))
    if peak_tf is None:
        peak_tf = _f((roof.get("ceiling") or {}).get("peak_tf"))

    cu_actual, cu_basis = None, ""
    if a_tf is not None and peak_tf:
        cu_actual = a_tf / peak_tf
        cu_basis = "hardware_peak"
        cu_src = "roofline.achieved_tf/peak_tf（硬件峰值）"
        cu_miss = ""
    elif a_tf is not None and ach_tf:
        cu_actual = a_tf / ach_tf
        cu_basis = "same_shape_achievable"
        cu_src = ("roofline.achieved_tf/%s（同形状可达口径）"
                  % (_ach_ref.get("basis") or "achievable_tf"))
        cu_miss = ""
    else:
        cu_src = ""
        cu_miss = "roofline 缺 achieved_tf/achievable_tf ⇒ 算力利用率算不出"
    metrics.append(_metric(
        "compute_util", cu_actual, compute_target, "ge",
        source=cu_src, blocks=(cu_basis == "hardware_peak"),
        basis=cu_basis, unknown=cu_miss))

    ar_actual = None
    ar_miss = "roofline 缺 achieved_tf/achievable_tf ⇒ 达成率算不出"
    if a_tf is not None and ach_tf:
        ar_actual = a_tf / ach_tf
        ar_miss = ""
    metrics.append(_metric(
        "achieved_ratio", ar_actual, ACHIEVED_RATIO_TARGET, "ge",
        source="roofline.achieved_tf/achievable_tf", blocks=True,
        unknown=ar_miss))

    lat = _f((roof.get("gaps") or {}).get("latency"))
    lat_miss = "roofline 缺 gaps.latency ⇒ 尾部/固定开销占比算不出"
    if lat is None:
        lat = _f(((roof.get("gap_evidence") or {}).get("latency") or {}).get("value"))
    if lat is not None:
        lat_miss = ""
    metrics.append(_metric(
        "latency_tail", lat, LATENCY_TAIL_MAX, "le",
        source="roofline.gaps.latency（roofline 自述 advisory，只显示不判收工）",
        blocks=False, unknown=lat_miss))

    for x in metrics:
        if x["actual"] is None and x["unknown"]:
            unknown.append("%s：%s" % (x["label"], x["unknown"]))

    # ---- 物理触顶（优先级最高）------------------------------------
    hit, why = False, ""
    if om is not None:
        try:
            hit, why = om.at_physical_ceiling(roof, m=m)
        except Exception:                                    # noqa: BLE001
            hit, why = False, ""

    met = [x["key"] for x in metrics if x["applies"] and x["met"] is True]
    short = [x["key"] for x in metrics
             if x["applies"] and x["blocks"] and x["met"] is False]
    unknown_metrics = [x["key"] for x in metrics
                       if x["applies"] and x["actual"] is None]
    blocking_known = [x for x in metrics
                      if x["applies"] and x["blocks"] and x["actual"] is not None]

    if hit:
        verdict = "ceiling"
    elif short:
        verdict = "short"
    elif not blocking_known:
        verdict = "unknown"
    else:
        verdict = "met"

    # ★ 分母质量门（真臂 attempt-27 教训，2026-12-05）：roofline 的 achievable
    #   若是 [diag]/torch matmul 这类**未调优下界**（且没能换成权威值），
    #   达成率只是上界，不得据此判 met —— 否则会把 44% 当成 71%「已达标」。
    if verdict == "met" and str(_ach_ref.get("quality") or "") == "lower_bound":
        verdict = "unknown"
        unknown.append("denominator_lower_bound：达成率分母是 diag 下界（%s），"
                       "需换成高质量实现实测的可达值后再判定"
                       % (_ach_ref.get("basis") or "achievable"))

    max_tf, ckind, upgrade, cnote = _ceiling_tf(roof)
    targets = {x["key"]: x["target"] for x in metrics}
    actual = {x["key"]: x["actual"] for x in metrics}
    return {
        "card": card.name,
        "status": ("ok" if not unknown else
                   ("unknown" if verdict == "unknown" else "partial")),
        "bound": str(roof.get("bound") or ""),
        "binding": str(roof.get("binding") or ""),
        "m": m,
        "shape": shape_name or (roof.get("shape") if isinstance(roof.get("shape"), str)
                                else ""),
        "targets": targets,
        "actual": actual,
        "metrics": metrics,
        "met": met, "short": short, "unknown_metrics": unknown_metrics,
        "achieved_tf": a_tf, "achievable_tf": ach_tf, "peak_tf": peak_tf,
        "achievable_basis": _ach_ref.get("basis"),
        "denominator_quality": _ach_ref.get("quality"),
        "headroom": (ach_tf / a_tf) if (a_tf and ach_tf and a_tf > 0) else None,
        "ceiling_tf": max_tf, "ceiling_kind": ckind,
        "upgrade_path": upgrade, "ceiling_note": cnote,
        "ceiling": {"hit": bool(hit), "why": why},
        "hardware": hardware_context(),
        "pmc": {
            "arch_vgpr": ((roof.get("pmc_crosscheck") or {}).get("arch_vgpr_pmc")),
            "residency_by_vgpr": ((roof.get("pmc_crosscheck") or {}).get("residency_by_vgpr")),
            "residency_by_lds": ((roof.get("pmc_crosscheck") or {}).get("residency_by_lds")),
            "likely_limiter": ((roof.get("pmc_crosscheck") or {}).get("likely_limiter")),
        },
        "verdict": verdict,
        "unknown": unknown,
        "note": _note(verdict, metrics, unknown),
    }


def _metric(key, actual, target, cmp, *, source="", blocks=True,
            lower_bound=False, basis="", unknown="") -> dict:
    m = {"key": key, "label": _METRIC_LABEL.get(key, key),
         "actual": actual, "target": _f(target), "cmp": cmp,
         "source": source, "blocks": bool(blocks), "applies": True,
         "lower_bound": bool(lower_bound), "basis": basis,
         "unknown": unknown, "met": None, "delta": None}
    if m["actual"] is None or m["target"] is None:
        return m
    if cmp == "le":
        m["met"] = bool(m["actual"] <= m["target"] + TOL)
        m["delta"] = m["actual"] - m["target"]
    else:
        m["met"] = bool(m["actual"] >= m["target"] - TOL)
        m["delta"] = m["actual"] - m["target"]
    return m


def _note(verdict, metrics, unknown) -> str:
    if verdict == "ceiling":
        return "已到物理极限（触顶即可停）"
    if verdict == "short":
        return "还有 %d 项硬目标未达标" % len(
            [x for x in metrics if x["applies"] and x["blocks"] and x["met"] is False])
    if verdict == "met":
        return "所有硬目标都已达到"
    return "目标不可判定（%s）" % ("；".join(unknown[:2]) if unknown else "缺数据")


# ══════════════════════════════════════════════════════════════════
# 文案（首屏一行 + 明细；给 agent 看，不是给机器读）
# ══════════════════════════════════════════════════════════════════
def _pct(x, nd=1) -> str:
    if x is None:
        return "—"
    return ("%." + str(nd) + "f%%") % (float(x) * 100)


def _slot(m) -> str:
    lab = m["label"]
    tgt = _pct(m["target"], 0)
    if m["target"] is None:
        return ("%s 未知/—" % lab) if m["actual"] is None \
            else ("%s %s/—" % (lab, _pct(m["actual"])))
    if m["actual"] is None:
        return "%s 未知/%s" % (lab, tgt)
    s = "%s %s/%s" % (lab, _pct(m["actual"]), tgt)
    if m["lower_bound"]:
        s += "（下界）"
    return s


def headline(ev: dict) -> str:
    """首屏那一行（不含前缀，`loop.py next` 自己加「性能目标  」）。"""
    if not ev:
        return ""
    slots = "  ".join(_slot(m) for m in ev.get("metrics") or [])
    v = ev.get("verdict")
    if v == "ceiling":
        tail = "→ 已到物理极限（可停）"
    elif v == "short":
        tail = "→ 未达标，还有 %d 项" % len(ev.get("short") or [])
    elif v == "met":
        tail = "→ 达标"
    else:
        tail = "→ 不可判定（缺数据）"
    return ("%s  %s" % (slots, tail)).strip()


def notes(ev: dict) -> list:
    """首屏的补充行（缩进显示）。只放**agent 必须知道**的：缺什么、为什么不算。"""
    if not ev:
        return []
    out = []
    for m in ev.get("metrics") or []:
        if m["actual"] is None and m["unknown"]:
            out.append("%s 不可判定：%s" % (m["label"], m["unknown"]))
        elif m["lower_bound"]:
            out.append("%s %s 是**下界** → 只报告，不作收工判据（来源：%s）"
                       % (m["label"], _pct(m["actual"]), m["source"]))
        elif m["key"] == "compute_util" and m.get("basis") == "same_shape_achievable":
            out.append("算力与达成率同口径（roofline 没给硬件峰值 peak_tf）"
                       "→ 只按达成率计数，不重复算一项")
        elif m["key"] == "latency_tail" and m["target"] is not None:
            out.append("尾部开销来自 roofline.gaps（卡片自述 advisory）→ 只显示，不判收工")
    # roofline 文本与 PMC 实测不一致（sticky 注释）→ 提示以 PMC 为准、需重 derive
    try:
        _roof = _read_json(Path(str(ev.get("card") or "")) / "roofline.json") \
            if ev.get("card") else {}
        _pmc = (_roof or {}).get("pmc_crosscheck") or {}
        _up = str(((_roof or {}).get("ceiling") or {}).get("upgrade_path") or "")
        _res = _pmc.get("residency_by_vgpr")
        if isinstance(_res, int) and _res != 1 and "residency_by_vgpr=1" in _up:
            out.append("⚠ roofline 文本与 PMC 不一致：`upgrade_path` 写 residency_by_vgpr=1，"
                       "但 pmc_crosscheck 实测=%d → 结构方向以 PMC 为准，"
                       "该 roofline 需重新 derive" % _res)
    except Exception:                                    # noqa: BLE001
        pass
    _hw = ev.get("hardware") or {}
    if _hw.get("nominal_tf"):
        _line = ("硬件上下文：BF16 matrix nominal %s TF@%s GHz"
                 % (_hw["nominal_tf"], _hw.get("nominal_clock_ghz")))
        if _hw.get("at_current_tf"):
            _line += ("（当前 DPM %s GHz 折算 %s TF）"
                      % ((_hw.get("clock") or {}).get("sclk_ghz_current"),
                         _hw["at_current_tf"]))
        if _hw.get("achievable_tf"):
            _line += ("；实测 achievable %s TF@%s GHz（达成率口径不变）"
                      % (_hw["achievable_tf"], _hw.get("achievable_clock_ghz")))
        out.append(_line)
    if ev.get("verdict") == "short" and ev.get("ceiling_tf"):
        _meas = ev.get("achieved_tf")
        out.append("roofline 当前结构上限 %s TF（%s，实测 %s TF）→ 要再上必须**换结构**：%s"
                   % (_num(ev["ceiling_tf"]), ev.get("ceiling_kind") or "ceiling",
                      _num(_meas), ev.get("upgrade_path") or "（upgrade_path 未给）"))
    return out


def _num(x) -> str:
    v = _f(x)
    return "—" if v is None else ("%g" % v)


def gap_text(ev: dict) -> str:
    """「还差多少」的具体数字（要求：不许只说『继续优化』）。"""
    if not ev:
        return "目标不可判定（perf_targets 不可用）"
    parts = []
    for m in ev.get("metrics") or []:
        if not (m["applies"] and m["blocks"]):
            continue
        if m["met"] is False:
            parts.append("%s %s / 目标 %s（差 %spt）"
                         % (m["label"], _pct(m["actual"]), _pct(m["target"], 0),
                            _pct(abs(m["delta"]), 1)[:-1] if m["delta"] is not None
                            else "?"))
        elif m["actual"] is None and m["unknown"]:
            parts.append("%s未知（%s）" % (m["label"], m["unknown"]))
    adv = [m for m in ev.get("metrics") or []
           if not m["blocks"] and m["actual"] is not None and m["met"] is False]
    txt = "还差：" + "；".join(parts) if parts else "目标已达标"
    if adv:
        txt += "；另（只报告）" + "、".join(
            "%s %s（目标 %s）" % (m["label"], _pct(m["actual"]), _pct(m["target"], 0))
            for m in adv)
    return txt


def brief(ev: dict) -> str:
    """达标/触顶时的一句话（写进 stop 的 why）。"""
    if not ev:
        return "性能目标不可判定（perf_targets 不可用）"
    if ev.get("verdict") == "ceiling":
        return "已到物理极限，停止：%s" % (ev.get("ceiling") or {}).get("why", "")
    items = ["%s %s/%s" % (m["label"], _pct(m["actual"]), _pct(m["target"], 0))
             for m in ev.get("metrics") or []
             if m["applies"] and m["blocks"] and m["actual"] is not None]
    txt = "、".join(items) if items else "（无可用判据）"
    if ev.get("verdict") == "short":
        return "未达标 —— %s" % gap_text(ev)
    if ev.get("verdict") == "unknown":
        _u = list(ev.get("unknown") or [])
        _more = ("（另 %d 项同类）" % (len(_u) - 2)) if len(_u) > 2 else ""
        return ("目标不可判定（%s%s）—— 不拿未知当达标，按原判据收工"
                % ("；".join(_u[:2]) or "缺数据", _more))
    extra = [x for x in (ev.get("unknown") or [])]
    return "达标：%s%s" % (txt, ("（另：%s）" % "；".join(extra)) if extra else "")


def _best_ledger_layer_us(card):
    """账本里**可采纳**记录的最快整层耗时（ms→us）；没有返回 None。"""
    import glob as _glob
    import json as _json
    best = None
    for f in _glob.glob(str(Path(card) / "runs" / "loop" / "*.jsonl")):
        try:
            lines = Path(f).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            if not ln.strip() or "cand_ms" not in ln:
                continue
            try:
                r = _json.loads(ln)
            except ValueError:
                continue
            if not str(r.get("decision") or "").startswith("ACCEPTED"):
                continue
            try:
                ms = float(r.get("cand_ms"))
            except (TypeError, ValueError):
                continue
            if best is None or ms < best[0]:
                best = (ms, str(r.get("tag") or ""), str(r.get("ts") or ""))
    return best


def _sync_achieved_from_counts(roof, roof_p, new_us, ms, tag, ts) -> dict:
    """没有线性缩放参考点时，**直接从 mmas/flops 算** achieved_tf 并落盘。

    为什么需要（2026-12-05）：`sync_achieved_from_ledger` 依赖
    `ceiling.measured_clean_2026_12_05.layer_us` 这个固化参考点，而多数卡
    的 roofline 没有它 ⇒ 返回 `no-ref` ⇒ `achieved_tf` 永远是 None ⇒
    perf gate 的主判据 `achieved_ratio` 恒 unknown（实测 op-flash-mla）。

    `mmas × 8192 FLOP / 实测秒 / 1e12` 不依赖任何历史参考值，
    只依赖「这条记录的 FLOP 数」和「实测耗时」两个独立事实。
    """
    import json as _j
    mm = _f((roof.get("result") or {}).get("mmas"))
    fl = _f(roof.get("flops")) or _f((roof.get("result") or {}).get("flops"))
    sec = new_us / 1e6
    if not sec:
        return {"status": "no-ref"}
    tf = None
    if mm:
        tf = (mm * 8192.0 / sec) / 1e12
    elif fl:
        tf = (fl / sec) / 1e12
    if not tf:
        return {"status": "no-ref"}
    roof["achieved_tf"] = round(float(tf), 2)
    roof["achieved_synced_at"] = {
        "from_ledger": {"ms": ms, "tag": tag, "ts": ts},
        "formula": "mmas*8192 / %s sec / 1e12" % round(sec, 9),
        "note": "无线性参考点，直接从 FLOP 数与实测耗时算",
    }
    try:
        roof_p.write_text(_j.dumps(roof, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        return {"status": "write-failed"}
    return {"status": "synced", "new_tf": roof["achieved_tf"],
            "old_tf": None, "ledger_ms": ms, "tag": tag}


def sync_achieved_from_ledger(card) -> dict:
    """把账本最快成绩同步进 roofline.achieved_tf（修「判据永远 short」）。

    根因（并行 Claude 缺陷清单 + 真臂史）：perf_targets 的分母读
    roofline.achieved_tf，而 roofline 只在 derive 时写；derive 需要
    roofline_inputs.measured_us，而那个又没有任何调用点 →
    achieved_tf 停在 2026-12-02，账本里更快的成绩（0.15696）从未反映。

    线性缩放（只在层耗时变快时更新）：
        new_tf = ref_tf * ref_layer_us / new_layer_us
    参考点：roofline.ceiling.measured_clean_2026_12_05.layer_us 与当时的 achieved_tf。
    幂等：变化 <0.5% 不写。
    """
    import json as _json
    card = Path(str(card))
    roof_p = card / "roofline.json"
    try:
        roof = _json.loads(roof_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "absent"}
    best = _best_ledger_layer_us(card)
    if not best:
        return {"status": "no-ledger"}
    ms, tag, ts = best
    new_us = ms * 1000.0
    # 稳定参考点：首次同步时把 (ref_tf, ref_layer_us) 固化到 `achieved_ref`，
    # 之后一直用它换算 —— 否则第二次会拿"已放大过的 achieved_tf"当参考 → 复合放大。
    ref = roof.get("achieved_ref") or {}
    if not (ref.get("tf") and ref.get("layer_us")):
        base = ((roof.get("ceiling") or {}).get("measured_clean_2026_12_05") or {})
        ref = {"tf": roof.get("achieved_tf"), "layer_us": base.get("layer_us")}
        if not (isinstance(ref["tf"], (int, float)) and ref["tf"] > 0
                and isinstance(ref["layer_us"], (int, float)) and ref["layer_us"] > 0):
            return _sync_achieved_from_counts(roof, roof_p, new_us, ms, tag, ts)
        roof["achieved_ref"] = ref
    ref_us = ref["layer_us"]
    ref_tf = ref["tf"]
    if not (isinstance(ref_us, (int, float)) and ref_us > 0
            and isinstance(ref_tf, (int, float)) and ref_tf > 0):
        return {"status": "no-ref"}
    old_tf = float(roof.get("achieved_tf") or ref_tf)   # 当前值
    new_tf = float(ref_tf) * float(ref_us) / new_us
    if abs(new_tf - old_tf) / old_tf < 0.005:
        return {"status": "fresh", "achieved_tf": old_tf, "ledger_ms": ms}
    roof["achieved_tf"] = round(new_tf, 2)
    ceil = roof.get("ceiling") or {}
    ceil["measured_tf"] = round(new_tf, 2)
    roof["ceiling"] = ceil
    roof["achieved_synced_at"] = {
        "from_ledger": {"ms": ms, "tag": tag, "ts": ts},
        "formula": "%s * %s / %s" % (old_tf, ref_us, new_us),
    }
    try:
        roof_p.write_text(_json.dumps(roof, ensure_ascii=False, indent=1) + chr(10),
                          encoding="utf-8")
    except OSError as e:
        return {"status": "error", "reason": str(e)}
    return {"status": "synced", "old_tf": old_tf, "new_tf": round(new_tf, 2),
            "ledger_ms": ms, "tag": tag}


def gate(card) -> tuple:
    # ★ 2026-12-05：先把账本最快成绩同步进 roofline（否则判据永远停在旧 achieved_tf）
    try:
        _sync = sync_achieved_from_ledger(card)
        if _sync.get("status") == "synced":
            print("[roofline] achieved_tf 同步：%s → %s（账本 %s/%s）"
                  % (_sync.get("old_tf"), _sync.get("new_tf"),
                     _sync.get("tag"), _sync.get("ledger_ms")))
    except Exception:                                    # noqa: BLE001
        pass
    """**收工门**：`(blocked, reason, ev)`。

    blocked=True ⇒ **不许 stop**，reason 已写成能给 agent 看的一句话
    （含「还差多少」的具体数字）；blocked=False ⇒ 允许 stop，reason 说明
    「达标」/「已到物理极限」/「目标不可判定」三者之一。
    """
    ev = evaluate(card)
    v = ev.get("verdict")
    if v == "short":
        return True, "目标未达标 —— %s" % gap_text(ev), ev
    if v == "ceiling":
        return False, brief(ev), ev
    if v == "met":
        return False, brief(ev), ev
    return False, brief(ev), ev


#: `nextstep` 那边允许 `stop` 的三种理由（与 `gate()` 的 blocked=False 一一对应）。
STOP_REASONS = ("met", "ceiling", "unknown")


def describe(ev: dict) -> dict:
    """给测试/报告用的稳定形状（不含内部临时字段）。"""
    return {
        "status": ev.get("status"), "verdict": ev.get("verdict"),
        "m": ev.get("m"), "targets": dict(ev.get("targets") or {}),
        "actual": dict(ev.get("actual") or {}),
        "short": list(ev.get("short") or []),
        "unknown": list(ev.get("unknown") or []),
        "headline": headline(ev), "gap": gap_text(ev), "brief": brief(ev),
    }


__all__ = ["TARGET_KEYS", "TOL", "ACHIEVED_RATIO_TARGET", "LATENCY_TAIL_MAX",
           "STOP_REASONS", "evaluate", "gate", "headline", "notes",
           "gap_text", "brief", "describe"]
