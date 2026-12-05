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

## 冻结口径（P0-A，2026-12-06；决策见 `docs/adr/ADR-001-roofline-denominator.md`）

`achieved_tf` 近期三次变动 89.67 → 102.49 → 54.73，根因是**分子/分母的测量范围
不是同一个**：`sync_achieved_from_ledger` 拿「同形状段（gemm1）的 FLOPs」除以
「整层账本耗时」，算出一个既不是段、也不是整层的数。同时 brief/status/roofline
各读各的字段。本版把口径冻结成**一个入口**：

    view = roofline_view(card)   # achieved / achievable / ceiling / binding / util 全从这里出

口径（写死，别处不许另算）：

```
achieved_tf   = FLOPs(该模型/该形状的测量范围) / measured_us(同一范围) / 1e6 / 1e12
achievable_tf = 按 DENOMINATOR_POLICY 取（同形状实测 > · > 纯算力地板 > unknown）
util          = achieved_tf / achievable_tf
gap/headroom  = achievable_tf / achieved_tf
断言          = achieved ≤ ceiling.max_tf ≤ achievable；0 ≤ util ≤ 1；
                binding ∈ BINDING_VALUES；分母来源（source/path/quality）可追溯
```

`measured_us` 只认**声明过、与 FLOPs 同范围**的三个来源（`roofline_inputs.json`
的 `shapes.<shape>.measured_us` → `roofline.t_actual_us/measured_us` →
`roofline.binding_evidence.measured_us`）。**账本整层耗时不再当段算力的分母** ——
范围不明就 `unknown`，绝不 fallback 到旧的不一致值（如 54.73）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # Plugins/ops
sys.path.insert(0, str(Path(__file__).resolve().parent))       # engine/
from _loader import load_module as _load_module  # noqa: E402

#: C 类静默吞错的 fail-closed 开关（P2-C，2026-12-06）。默认关 = 旧行为；
#: `OPS_FAILCLOSED=1/true/yes/on` 时把「静默吞错」变成 stderr 显式告警（必要时拒/记问题）。
FAILCLOSED_ENV = "OPS_FAILCLOSED"


def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。

    这里只做可见性：perf_targets 的分母/判据直接决定 stop 门，改返回值会动
    判停语义（P2-C 明确禁止）—— 所以 C 类 #38/#40/#43 只告警、不改判据。
    """
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True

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
# 分母口径（冻结；ADR-001）—— 唯一声明，消费方只许解释，不许另挑
# ══════════════════════════════════════════════════════════════════
#: achievable（达成率分母）来源优先级。**列表顺序即优先级**（rank 越小越优先）。
#: 每一档的 `accept` 是机器判据，`why` 是给人看的理由（含历史 bug 证据）。
DENOMINATOR_POLICY = (
    {
        "rank": 1,
        "source": "roofline_inputs.kwargs.same_shape_measured",
        "path": "roofline_inputs.json:kwargs.achievable_tf",
        "accept": "数值 > 0，且 kwargs.achievable_basis 为空或含 "
                  "same_shape/measured/同形状",
        "quality": "authoritative",
        "why": "卡片自带的**同形状实测可达**输入。derive 的分母就从这里来，"
               "换实现不会漂。最高优先级。",
    },
    {
        "rank": 2,
        "source": "achievable_tf_dense_reference",
        "path": "roofline.json:achievable_tf_dense_reference",
        "accept": "数值 > 0（新 schema：achievable_tf 是结构上限，不是分母）",
        "quality": "authoritative（按 achievable_source 判质量）",
        "why": "derive 写出的同形状 dense 参考；与 roofline_inputs 同源，"
               "inputs 缺时用它。",
    },
    {
        "rank": 3,
        "source": "roofline.achievable_tf（旧 schema 兼容）",
        "path": "roofline.json:achievable_tf",
        "accept": "`achievable_tf_dense_reference` 缺/为 null（旧 schema 语义），"
                  "且数值不等于结构上限",
        "quality": "authoritative | lower_bound | unknown（按 achievable_source 判）",
        "why": "旧卡只有这个字段，语义就是同形状可达。**新 schema 的 "
               "achievable_tf（= 结构上限 90.0）绝不许当分母** —— 那是 attempt-19 "
               "把 89.67/90 = 99.6% 误判「物理触顶」的老 bug。",
    },
    {
        "rank": 4,
        "source": "achievable_tf_pure_compute",
        "path": "roofline.json:achievable_tf_pure_compute",
        "accept": "数值 > 0",
        "quality": "pure_compute",
        "why": "只受**算力地板**约束（忽略内存地板），对 memory-bound 卡偏乐观；"
               "只在前三档都缺时兜底，必须带 quality=pure_compute 供消费方降权。",
    },
)

#: 四档全缺时的行为：显式 unknown（不猜、不回落历史/标称峰值）。
DENOMINATOR_FALLBACK = "unknown"

#: `binding` 合法枚举（消费方只许渲染/比较这个集合里的值；缺/非法 → unknown）。
BINDING_VALUES = ("compute", "memory", "latency", "occupancy",
                  "grid_quantization", "padding", "gather", "mixed", "unknown")

#: 一致性断言的容差（相对误差 2%：实测噪声之外才算矛盾）。
VIEW_TOL = 0.02


def denominator_policy() -> dict:
    """分母口径的唯一声明（ADR-001）。返回**新 dict**，调用方改不坏全局。"""
    return {
        "schema": 1,
        "id": "ADR-001",
        "frozen_at": "2026-12-06",
        "achievable_priority": [dict(x) for x in DENOMINATOR_POLICY],
        "fallback": DENOMINATOR_FALLBACK,
        "achieved_formula": ("achieved_tf = FLOPs(scope) / (measured_us(scope) / 1e6)"
                             " / 1e12；measured_us 必须与 FLOPs 同 scope，"
                             "账本整层耗时不得当段算力分母"),
        "util_formula": "util = achieved_tf / achievable_tf",
        "gap_formula": "gap = achievable_tf / achieved_tf",
        "assertions": [
            "achieved_tf <= ceiling.max_tf（<= +2%）",
            "ceiling.max_tf <= achievable_tf（<= +2%）",
            "0 <= util <= 1",
            "binding ∈ BINDING_VALUES",
            "denominator.source/path/quality 非空（可追溯）",
        ],
        "binding_values": list(BINDING_VALUES),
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
    except Exception as e:                             # noqa: BLE001
        # ★ C 类 #38（P2-C）：loop.db_dir 拿不到 → 账本目录候选缺失（分母少
        #   一条账本来源）。开关开时显式告警；仍按旧布局退回卡内 runs/loop。
        _failclosed_warn(
            "perf_targets._leb_bw_from_ledger",
            "账本路径无法从 loop.db_dir 取得（%s: %s）—— 分母少一条账本来源，"
            "退回卡内 runs/loop" % (type(e).__name__, e))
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
    except Exception as e:                             # noqa: BLE001
        # ★ C 类 #40（P2-C）：同 #38，账本 best 缺失。开关开时显式告警；
        #   仍退回卡内 runs/loop，返回值语义不变。
        _failclosed_warn(
            "perf_targets._ledger_best_us",
            "账本路径无法从 loop.db_dir 取得（%s: %s）—— 账本 best 可能缺失，"
            "退回卡内 runs/loop" % (type(e).__name__, e))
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
# 冻结口径的唯一入口：`roofline_view(card)`
#
# achieved / achievable / ceiling / binding / util 全部只从这一个函数出。
# brief / status / roofline 消费方不再各读各的字段（ADR-001）。
# ══════════════════════════════════════════════════════════════════
def _inputs_doc(card) -> dict:
    """`<卡>/roofline_inputs.json`；读不到返回 {}（缺 = 未知，不构造）。"""
    if card is None:
        return {}
    d = _read_json(Path(str(card)) / "roofline_inputs.json")
    return d if isinstance(d, dict) else {}


def _view_shape(roof: dict, inputs: dict) -> str:
    """view 用的形状名：roofline.shape 优先；否则 inputs 只有单档时用它。"""
    s = roof.get("shape")
    if isinstance(s, str) and s.strip():
        return s.strip()
    shapes = inputs.get("shapes") if isinstance(inputs, dict) else {}
    if isinstance(shapes, dict) and len(shapes) == 1:
        return str(next(iter(shapes)))
    return ""


def _pick_measured_us(inputs: dict, shape: str) -> tuple:
    """`(measured_us, path)`：**与 FLOPs 同范围**的实测输入（自我声明口径）。"""
    shapes = inputs.get("shapes") if isinstance(inputs, dict) else {}
    shapes = shapes if isinstance(shapes, dict) else {}
    name = shape if isinstance(shape, str) else ""
    entry = shapes.get(name) if name else None
    if not isinstance(entry, dict) and len(shapes) == 1:
        name = str(next(iter(shapes)))
        entry = shapes.get(name)
    if isinstance(entry, dict):
        us = _f(entry.get("measured_us"))
        if us is not None and us > 0:
            return us, "roofline_inputs.json:shapes.%s.measured_us" % name
    return None, ""


def _den_quality(om, text) -> str:
    """分母证据质量：`authoritative` / `lower_bound` / `unknown`。

    判据复用 `opt_matrix._achievable_quality`（唯一声明），拿不到才用同款兜底；
    不在这里另立一套关键词表。
    """
    fn = getattr(om, "_achievable_quality", None) if om is not None else None
    if callable(fn):
        try:
            return str(fn(text) or "unknown")
        except Exception:                                    # noqa: BLE001
            pass
    t = str(text or "").lower()
    if any(k in t for k in ("[diag]", "diagnostic", "torch matmul",
                            "torch.matmul", "未调优", "lower bound", "下界")):
        return "lower_bound"
    if any(k in t for k in ("hipblaslt", "graph replay", "opt-report", "vendor",
                            "same_shape_measured", "同形状")):
        return "authoritative"
    return "unknown"


def _is_structure_number(roof: dict, value) -> bool:
    """这个 `achievable_tf` 是不是**结构上限**（而不是达成率分母）？

    典型：新 schema 的 `achievable_tf` = `ceiling.occupancy_bound_tf` = 90.0
    （attempt-19 拿它当分母 → 99.6% → 误判触顶）。判据：字段自述含「同结构 /
    structure」，或数值与 ceiling 的结构上限在 2% 内相等。**不猜**：没有证据就 False。
    """
    v = _f(value)
    if v is None or v <= 0:
        return False
    basis = str(roof.get("achievable_tf_basis")
                or roof.get("achievable_source") or "").lower()
    if any(k in basis for k in ("同结构", "structure", "结构上限",
                                "structure_ceiling")):
        return True
    c = roof.get("ceiling") if isinstance(roof.get("ceiling"), dict) else {}
    for key in ("max_tf_at_current_grid", "occupancy_bound_tf", "grid_bound_tf"):
        b = _f(c.get(key))
        if b is not None and b > 0 and abs(v - b) / b <= VIEW_TOL:
            return True
    return False


def _denominator(roof: dict, inputs: dict, shape: str, om) -> dict:
    """按 `DENOMINATOR_POLICY` 取 achievable_tf（严格逐档，缺了不猜）。"""
    rejected = []

    def _reject(rank, source, value, why):
        rejected.append({"rank": rank, "source": source,
                         "value": (round(float(value), 4)
                                   if isinstance(value, (int, float)) and
                                   not isinstance(value, bool) else value),
                         "why": why})

    # ── rank 1：roofline_inputs.kwargs (same_shape_measured) ─────────
    kw = inputs.get("kwargs") if isinstance(inputs, dict) else {}
    kw = kw if isinstance(kw, dict) else {}
    v1 = _f(kw.get("achievable_tf"))
    basis1 = str(kw.get("achievable_basis") or "")
    src1 = str(kw.get("achievable_source") or "")
    if v1 is not None and v1 > 0:
        ok_basis = (not basis1) or any(
            k in (basis1 + " " + src1).lower()
            for k in ("same_shape", "measured", "同形状"))
        if ok_basis:
            q = _den_quality(om, " ".join((basis1, src1)))
            if q == "unknown" and ok_basis:
                q = "authoritative"
            return {"tf": float(v1), "source": "roofline_inputs.kwargs.achievable_tf",
                    "path": "roofline_inputs.json:kwargs.achievable_tf",
                    "basis": basis1 or "same_shape_measured", "quality": q,
                    "policy_rank": 1, "structure_ceiling_tf": None,
                    "rejected": rejected}
        _reject(1, "roofline_inputs.kwargs.achievable_tf", v1,
                "achievable_basis=%r 不是同形状实测口径" % basis1)
    elif v1 is not None:
        _reject(1, "roofline_inputs.kwargs.achievable_tf", v1, "非正数")

    # ── rank 2：roofline.achievable_tf_dense_reference ──────────────
    v2 = _f(roof.get("achievable_tf_dense_reference"))
    if v2 is not None and v2 > 0:
        text2 = " ".join((str(roof.get("achievable_source") or ""),
                          str(roof.get("achievable_tf_basis") or "")))
        return {"tf": float(v2),
                "source": "achievable_tf_dense_reference",
                "path": "roofline.json:achievable_tf_dense_reference",
                "basis": "dense_reference", "quality": _den_quality(om, text2),
                "policy_rank": 2,
                "structure_ceiling_tf": _f(roof.get("achievable_tf")),
                "rejected": rejected}

    # ── rank 3：旧 schema 的 achievable_tf（= 同形状可达）───────────
    v3 = _f(roof.get("achievable_tf"))
    if v3 is not None and v3 > 0:
        # 新 schema（dense_reference 存在）下 achievable_tf 是结构上限；
        # 或数值本身等于结构上限 → 都不能当分母。
        if _is_structure_number(roof, v3):
            _reject(3, "roofline.achievable_tf", v3,
                    "该值是结构上限（新 schema 语义 / 等于 ceiling 上限），"
                    "不是达成率分母")
        else:
            text3 = " ".join((str(roof.get("achievable_source") or ""),
                              str(roof.get("achievable_tf_basis") or "")))
            return {"tf": float(v3),
                    "source": "roofline.achievable_tf（旧 schema 兼容）",
                    "path": "roofline.json:achievable_tf",
                    "basis": str(roof.get("achievable_tf_basis")
                                 or "legacy_achievable_tf"),
                    "quality": _den_quality(om, text3), "policy_rank": 3,
                    "structure_ceiling_tf": None, "rejected": rejected}
    elif v3 is not None:
        _reject(3, "roofline.achievable_tf", v3, "非正数")

    # ── rank 4：纯算力地板（偏乐观，只兜底）────────────────────────
    v4 = _f(roof.get("achievable_tf_pure_compute"))
    if v4 is not None and v4 > 0:
        return {"tf": float(v4), "source": "achievable_tf_pure_compute",
                "path": "roofline.json:achievable_tf_pure_compute",
                "basis": str(roof.get("achievable_tf_basis") or "pure_compute"),
                "quality": "pure_compute", "policy_rank": 4,
                "structure_ceiling_tf": None, "rejected": rejected}
    elif v4 is not None:
        _reject(4, "achievable_tf_pure_compute", v4, "非正数")

    return {"tf": None, "source": None, "path": None, "basis": None,
            "quality": "unknown", "policy_rank": None,
            "structure_ceiling_tf": None, "rejected": rejected}


def _ceiling_block(roof: dict, den: dict) -> dict:
    """结构上限（`ceiling.max_tf_at_current_grid`，缺了退 occupancy/grid 界）。"""
    c = roof.get("ceiling") if isinstance(roof.get("ceiling"), dict) else {}
    tf, src = _f(c.get("max_tf_at_current_grid")), \
        "roofline.ceiling.max_tf_at_current_grid"
    if tf is None:
        for key in ("occupancy_bound_tf", "grid_bound_tf"):
            v = _f(c.get(key))
            if v is not None and v > 0:
                tf = v
                src = "roofline.ceiling.%s" % key
                break
    if tf is None and _f(den.get("structure_ceiling_tf")) is not None:
        tf = _f(den["structure_ceiling_tf"])
        src = "roofline.achievable_tf（新 schema：结构上限）"
    return {"max_tf": tf, "source": src if tf is not None else "",
            "kind": str(c.get("kind") or ""),
            "upgrade_path": str(c.get("upgrade_path") or ""),
            "note": str(c.get("note") or "")}


def _flops_of(roof: dict):
    """`(FLOPs, basis)`：模型算力分子；`mmas × 8192` 与 `flops` 二选一。"""
    fl = _f(roof.get("flops"))
    if fl is None:
        fl = _f((roof.get("result") or {}).get("flops"))
    if fl is not None:
        return fl, "flops"
    mm = _f((roof.get("result") or {}).get("mmas"))
    if mm is not None and mm > 0:
        return mm * 8192.0, "mmas×8192"
    return None, ""


def _achieved_candidates(roof: dict, shape: str, inputs: dict) -> list:
    """achieved_tf 的候选来源，**按同步范围可信度排序**。

    只认「FLOPs 与 measured_us 同范围」的来源；账本整层耗时**不在此列** ——
    范围不明的高频错误正是 54.73 的来源（段 FLOPs ÷ 整层 ms）。
    """
    out = []
    fl, fbasis = _flops_of(roof)
    seen_us = set()

    def _tf(us):
        return (fl / float(us)) / 1e6 if (fl and us and us > 0) else None

    if fl is not None:
        us, path = _pick_measured_us(inputs, shape)
        if us is not None:
            tf = _tf(us)
            if tf:
                seen_us.add(round(float(us), 9))
                out.append({"tf": tf, "scope": "measured_same_scope",
                            "source": "roofline_inputs.shapes.<shape>.measured_us",
                            "path": path, "measured_us": float(us),
                            "flops": fl, "flops_basis": fbasis,
                            "formula": "FLOPs / measured_us / 1e6"})
        declared = _f(roof.get("t_actual_us"))
        dpath = "roofline.json:t_actual_us"
        if declared is None:
            declared = _f(roof.get("measured_us"))
            dpath = "roofline.json:measured_us"
        if declared is not None and round(float(declared), 9) not in seen_us:
            tf = _tf(declared)
            if tf:
                seen_us.add(round(float(declared), 9))
                out.append({"tf": tf, "scope": "declared_roofline",
                            "source": "roofline.t_actual_us/measured_us",
                            "path": dpath, "measured_us": float(declared),
                            "flops": fl, "flops_basis": fbasis,
                            "formula": "FLOPs / measured_us / 1e6"})
        be = _f((roof.get("binding_evidence") or {}).get("measured_us")) \
            if isinstance(roof.get("binding_evidence"), dict) else None
        if be is not None and round(float(be), 9) not in seen_us:
            tf = _tf(be)
            if tf:
                seen_us.add(round(float(be), 9))
                out.append({"tf": tf, "scope": "declared_binding_evidence",
                            "source": "roofline.binding_evidence.measured_us",
                            "path": "roofline.binding_evidence.measured_us",
                            "measured_us": float(be), "flops": fl,
                            "flops_basis": fbasis,
                            "formula": "FLOPs / measured_us / 1e6"})
    stored = _f(roof.get("achieved_tf"))
    if stored is not None and stored > 0:
        out.append({"tf": stored, "scope": "stored",
                    "source": "roofline.achieved_tf",
                    "path": "roofline.json:achieved_tf",
                    "measured_us": None, "flops": fl,
                    "flops_basis": fbasis, "formula": "原样（账本/derive 写入）"})
    return out


def _achieved_conflict(tf, ceiling_measured, achievable):
    """候选 achieved 与**同范围**硬证据矛盾吗？返回原因（空=通过）。"""
    v = _f(tf)
    if v is None or v <= 0:
        return "数值无效"
    cm = _f(ceiling_measured)
    if cm is not None and cm > 0 and abs(v - cm) / cm > VIEW_TOL:
        return ("与 roofline.ceiling.measured_tf=%g 不一致（差 %.1f%%，"
                "同一测量范围的硬记录）" % (cm, abs(v - cm) / cm * 100.0))
    b = _f(achievable)
    if b is not None and b > 0 and v > b * (1.0 + VIEW_TOL):
        return "超过 achievable_tf=%g（物理上不可达）" % b
    return ""


def _achieved_block(roof: dict, den: dict, candidates: list) -> dict:
    """按候选顺序取第一个**通过一致性检查**的 achieved；全不过 → unknown。

    两类候选待遇不同（ADR-001）：
      · **self-declared measured scope**（roofline_inputs / t_actual_us /
        binding_evidence 的 measured_us + FLOPs）→ 直接采信：这是 derive 的
        声明输入，分子分母同范围，**不拿别处的历史值去否它**（`ceiling.measured_tf`
        本身可能正是被混合口径写坏的 102.49/54.73）；
      · **stored** `roofline.achieved_tf` → 必须过 `_achieved_conflict`
        （与 ceiling.measured_tf / achievable 对账），不一致就拒，绝不 fallback。
    """
    cm = _f((roof.get("ceiling") or {}).get("measured_tf")) \
        if isinstance(roof.get("ceiling"), dict) else None
    ach = den.get("tf")
    rejected = []
    for c in candidates:
        if c.get("scope") in ("measured_same_scope", "declared_roofline",
                              "declared_binding_evidence"):
            return dict(c, rejected=rejected, why="")
        why = _achieved_conflict(c["tf"], cm, ach)
        if not why:
            return dict(c, rejected=rejected, why="")
        rejected.append({"source": c["source"],
                         "tf": round(float(c["tf"]), 4), "why": why})
    why = ("缺 FLOPs + 同范围 measured_us，且 roofline.achieved_tf 也没通过一致性"
           "检查 → unknown（拒绝 fallback 到不一致的历史值）")
    if rejected:
        why = ("所有 achieved 候选都与口径矛盾 → unknown（**拒绝 fallback**）："
               + "；".join("%s %g：%s" % (x["source"], x["tf"], x["why"])
                           for x in rejected))
    return {"tf": None, "scope": None, "source": None, "path": None,
            "measured_us": None, "flops": None, "flops_basis": "",
            "formula": "", "rejected": rejected, "why": why}


def _mk_check(cid, label, ok, *, critical=False, detail="") -> dict:
    return {"id": cid, "label": label,
            "ok": (None if ok is None else bool(ok)),
            "critical": bool(critical), "detail": detail}


def roofline_view(card, *, roof=None, roofline_inputs=None) -> dict:
    """**冻结口径的唯一入口**：achieved / achievable / ceiling / binding / util。

    参数：
      · `card`：卡目录（读 `roofline.json` / `roofline_inputs.json`）；
      · `roof` / `roofline_inputs`：已读好的 dict（测试/批量消费方免二次读盘）。

    返回（**所有字段都给，缺的就是 None/空；绝不构造数值**）：

        achieved_tf / achievable_tf / ceiling_tf   float|None
        util / achieved_ratio     achieved/achievable（0..1；算不出 None）
        gap / headroom            achievable/achieved（「还差几倍」）
        binding                   BINDING_VALUES 之一（缺/非法 → "unknown"）
        achieved                  {tf, source, scope, path, measured_us, formula, rejected}
        denominator               {tf, source, path, basis, quality, policy_rank, rejected}
        ceiling                   {max_tf, source, kind, upgrade_path, note}
        checks                    [{id, label, ok: true|false|null, critical, detail}]
        consistent                bool（没有任何断言为 False）
        status                    ok | partial | unknown
        unknown / warnings        人话原因（缺什么 / 哪里不一致）

    断言（S1 gate 的机器判据）：
      ① achieved_tf ≤ ceiling.max_tf ≤ achievable_tf（各留 2% 容差）；
      ② 0 ≤ util ≤ 1；
      ③ binding ∈ BINDING_VALUES；
      ④ denominator.source/path/quality 非空（可追溯）。
    任一条为 False → `consistent=False`、`status=partial`；缺数据 → `unknown`
    列表写明缺哪个字段，**不拿不一致的历史值兜底**（ADR-001 的 54.73 教训）。
    """
    card_p = Path(str(card)) if card is not None else None
    if not isinstance(roof, dict):
        roof = _read_json(card_p / "roofline.json") if card_p is not None else {}
    if not isinstance(roofline_inputs, dict):
        roofline_inputs = _inputs_doc(card_p)
    om = _opt_matrix()
    shape = _view_shape(roof, roofline_inputs)

    den = _denominator(roof, roofline_inputs, shape, om)
    ceil = _ceiling_block(roof, den)
    ach = _achieved_block(roof, den, _achieved_candidates(roof, shape,
                                                          roofline_inputs))
    a, b, c = _f(ach.get("tf")), _f(den.get("tf")), _f(ceil.get("max_tf"))
    util = (a / b) if (a is not None and b is not None and b > 0) else None
    gap = (b / a) if (a is not None and b is not None and a > 0) else None

    raw_binding = str(roof.get("binding") or "").strip().lower()
    binding = raw_binding if raw_binding in BINDING_VALUES else "unknown"

    unknown, warnings, checks = [], [], []

    # ① 分母可追溯（缺 → unknown；不给「标称峰值/历史值」兜底）
    if b is None:
        checks.append(_mk_check(
            "denominator_traceable", "分母来源", None, critical=True,
            detail="DENOMINATOR_POLICY 四档全缺"))
        unknown.append("achievable_tf 不可得：%s 四档全缺 → unknown"
                       "（不用标称峰值/历史值兜底）"
                       % " / ".join(x["source"] for x in DENOMINATOR_POLICY))
    else:
        checks.append(_mk_check(
            "denominator_traceable", "分母来源", bool(den.get("path")
                                                  and den.get("quality")),
            critical=True,
            detail="%s（rank %s，quality=%s）"
                   % (den.get("source"), den.get("policy_rank"),
                      den.get("quality"))))

    # ② achieved 可追溯（缺 → unknown）
    if a is None:
        checks.append(_mk_check("achieved_traceable", "分子来源", None,
                                critical=True, detail=ach.get("why") or ""))
        unknown.append("achieved_tf 不可得：%s" % (ach.get("why") or "缺数据"))
    else:
        checks.append(_mk_check(
            "achieved_traceable", "分子来源", True, critical=True,
            detail="%s（%s）" % (ach.get("source"), ach.get("scope"))))

    # ③ 硬一致性断言（S1 gate）
    checks.append(_mk_check(
        "achieved_le_ceiling", "achieved ≤ ceiling", None if (a is None or c is None)
        else (a <= c * (1.0 + VIEW_TOL)), critical=False,
        detail=("achieved=%s / ceiling=%s" % (_num(a), _num(c)))
        if (a is not None and c is not None) else "缺数据，无法断言"))
    checks.append(_mk_check(
        "ceiling_le_achievable", "ceiling ≤ achievable",
        None if (c is None or b is None) else (c <= b * (1.0 + VIEW_TOL)),
        critical=False,
        detail=("ceiling=%s / achievable=%s" % (_num(c), _num(b)))
        if (c is not None and b is not None) else "缺数据，无法断言"))
    in_range = None if util is None else (0.0 <= util <= 1.0)
    checks.append(_mk_check(
        "util_in_0_1", "0 ≤ util ≤ 1", in_range, critical=True,
        detail="util=%s" % _pct(util) if util is not None else "缺数据"))
    if util is not None and not in_range:
        unknown.append("util=%0.3f 不在 [0,1]（achieved/achievable 口径矛盾）→"
                       " util=unknown，不发布不一致比值" % util)
        util = None

    # ④ binding 合法
    checks.append(_mk_check(
        "binding_legal", "binding 合法",
        None if not raw_binding else (raw_binding in BINDING_VALUES),
        critical=False,
        detail=("binding=%r" % raw_binding) if raw_binding else "roofline 未给 binding"))
    if raw_binding and raw_binding not in BINDING_VALUES:
        warnings.append("binding=%r 不在合法枚举 %s → 按 unknown 处理"
                        % (raw_binding, list(BINDING_VALUES)))
    elif not raw_binding:
        warnings.append("roofline 没给 binding（view 输出 unknown，不猜）")

    # ⑤ 附加对账（软判据，只报告）：ceiling.measured_tf / gaps
    cm = _f((roof.get("ceiling") or {}).get("measured_tf")) \
        if isinstance(roof.get("ceiling"), dict) else None
    ok_cm = None
    if a is not None and cm is not None and cm > 0:
        ok_cm = abs(a - cm) / cm <= VIEW_TOL
    checks.append(_mk_check(
        "achieved_matches_ceiling_measured", "achieved ↔ ceiling.measured_tf",
        ok_cm, detail=("achieved=%s / ceiling.measured_tf=%s（同范围硬记录）"
                       % (_num(a), _num(cm)))
        if ok_cm is not None else "缺其一，跳过"))
    gaps = roof.get("gaps") if isinstance(roof.get("gaps"), dict) else {}
    gc = _f(gaps.get("compute"))
    ok_gc = None
    if a is not None and b is not None and b > 0 and gc is not None:
        ok_gc = abs((1.0 - a / b) - gc) <= VIEW_TOL
    checks.append(_mk_check(
        "achieved_matches_compute_gap", "achieved ↔ gaps.compute",
        ok_gc, detail=("1-achieved/achievable=%s / gaps.compute=%s"
                       % (_pct(1.0 - a / b) if (a is not None and b) else "—",
                          _pct(gc) if gc is not None else "—"))
        if ok_gc is not None else "缺其一，跳过"))
    rg = _f(roof.get("gap"))
    ok_rg = None
    if gap is not None and rg is not None and rg > 0:
        ok_rg = abs(gap - rg) / rg <= VIEW_TOL
    checks.append(_mk_check(
        "gap_matches_roofline_gap", "achievable/achieved ↔ roofline.gap",
        ok_rg, detail=("重算 gap=%s / roofline.gap=%s"
                       % (_num(gap), _num(rg))) if ok_rg is not None else "缺其一，跳过"))

    # 存量字段漂移：`roofline.json:achieved_tf` 与冻结口径重算值不一致时**只告警**
    # （数据本身不许改；所有渲染一律读 roofline_view，旧值不再进结论）。1.0 的漂移
    # 正是「89.67→102.49→54.73」这类历史值，必须显式点名而不是静默忽略。
    stored_a = _f(roof.get("achieved_tf"))
    if (a is not None and stored_a is not None and stored_a > 0
            and abs(a - stored_a) / stored_a > VIEW_TOL):
        warnings.append(
            "roofline.json:achieved_tf=%s 与冻结口径重算的 achieved=%s 差 %.0f%%"
            " → 一律以 roofline_view 为准（旧值不再被 brief/status/roofline 渲染消费）"
            % (_num(stored_a), _num(a),
               abs(a - stored_a) / stored_a * 100.0))

    # 汇总
    for x in checks:
        if x["ok"] is False:
            warnings.append("一致性断言不成立：%s（%s）"
                            % (x["label"], x.get("detail") or "—"))
    if c is None:
        warnings.append("ceiling.max_tf 缺失 → 无法断言 achieved ≤ ceiling ≤ achievable"
                        "（不拿 achievable 冒充上限）")
    if den.get("quality") == "pure_compute":
        warnings.append("分母是 pure_compute（只受算力地板约束，偏乐观）：只可用于"
                        "排序，判达标前应补同形状实测分母")
    if isinstance(den.get("rejected"), list):
        for r in den["rejected"]:
            warnings.append("分母候选被拒（rank %s %s=%s）：%s"
                            % (r.get("rank"), r.get("source"),
                               r.get("value"), r.get("why")))
    for r in ach.get("rejected") or []:
        warnings.append("achieved 候选被拒（%s=%s）：%s"
                        % (r.get("source"), r.get("tf"), r.get("why")))

    failed = [x for x in checks if x["ok"] is False]
    consistent = bool(a is not None and b is not None and util is not None
                      and not failed)
    if a is None or b is None or util is None:
        status = "unknown"
    elif failed or c is None:
        status = "partial"
    else:
        status = "ok"

    return {
        "schema": 1, "card": card_p.name if card_p is not None else "",
        "shape": shape,
        "binding": binding, "binding_raw": raw_binding,
        "achieved_tf": a, "achievable_tf": b, "ceiling_tf": c,
        "util": util, "achieved_ratio": util,
        "gap": gap, "headroom": gap,
        "achieved": ach, "denominator": den, "ceiling": ceil,
        "checks": checks, "consistent": consistent, "status": status,
        "unknown": unknown, "warnings": warnings,
        "policy_rank": den.get("policy_rank"),
        "policy_id": "ADR-001",
    }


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

    # ★ 冻结口径（ADR-001，2026-12-06）：achieved / achievable / ceiling / binding /
    #   util 只从 roofline_view 出 —— 本函数**不再**各自读字段重算。
    #   之前 achieved_tf 三次变动（89.67→102.49→54.73）就是多源重算 + 分子分母
    #   测量范围不一致造成的；统一入口后 brief/status/roofline 才能同源。
    view = roofline_view(card, roof=roof)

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

    # ---- achieved / achievable：唯一来源 = roofline_view（ADR-001）----
    a_tf = _f(view.get("achieved_tf"))
    ach_tf = _f(view.get("achievable_tf"))
    peak_tf = _f(roof.get("peak_tf"))
    if peak_tf is None:
        peak_tf = _f((roof.get("ceiling") or {}).get("peak_tf"))

    cu_actual, cu_basis = None, ""
    if a_tf is not None and peak_tf:
        cu_actual = a_tf / peak_tf
        cu_basis = "hardware_peak"
        cu_src = "roofline_view.achieved_tf/peak_tf（硬件峰值）"
        cu_miss = ""
    elif a_tf is not None and ach_tf:
        cu_actual = a_tf / ach_tf
        cu_basis = "same_shape_achievable"
        cu_src = ("roofline_view.achieved_tf/%s（同形状可达口径）"
                  % ((view.get("denominator") or {}).get("source")
                     or "achievable_tf"))
        cu_miss = ""
    else:
        cu_src = ""
        cu_miss = ("roofline_view 缺 achieved_tf/achievable_tf（或数据不一致）"
                   "⇒ 算力利用率算不出")
    metrics.append(_metric(
        "compute_util", cu_actual, compute_target, "ge",
        source=cu_src, blocks=(cu_basis == "hardware_peak"),
        basis=cu_basis, unknown=cu_miss))

    ar_actual = _f(view.get("util"))
    ar_miss = ""
    if ar_actual is None:
        ar_miss = ("roofline_view 缺 achieved_tf/achievable_tf ⇒ 达成率算不出（%s）"
                   % ("；".join((view.get("unknown") or [])[:2]) or "缺数据"))
    metrics.append(_metric(
        "achieved_ratio", ar_actual, ACHIEVED_RATIO_TARGET, "ge",
        source="roofline_view.achieved_tf/achievable_tf（%s）"
               % ((view.get("denominator") or {}).get("source") or "achievable_tf"),
        blocks=True, unknown=ar_miss))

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
    # roofline_view 的 unknown/warning 也带进 evaluate 的「缺什么」清单
    # （WARNING 不是 unknown，只记在 view["warnings"]，不改变 verdict）。
    for _u in (view.get("unknown") or []):
        if _u not in unknown:
            unknown.append(_u)

    # ---- 物理触顶（优先级最高）------------------------------------
    # ★ 用 view 冻结后的 achieved/achievable 判，而不是 raw roofline 字段：
    #   否则 raw.achieved_tf=54.73 会把 util 压成 25.6%，physical-ceiling 的
    #   判据与达成率门各看一套数（同一个病，ADR-001）。
    hit, why = False, ""
    if om is not None:
        _hit_roof = dict(roof)
        if a_tf is not None:
            _hit_roof["achieved_tf"] = a_tf
        if ach_tf is not None:
            _hit_roof["achievable_tf"] = ach_tf
            _hit_roof.pop("achievable_tf_dense_reference", None)
        try:
            hit, why = om.at_physical_ceiling(_hit_roof, m=m)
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
    #   质量判定随分母走 roofline_view（唯一入口），不再各处自己判。
    _den = view.get("denominator") or {}
    if verdict == "met" and str(_den.get("quality") or "") == "lower_bound":
        verdict = "unknown"
        unknown.append("denominator_lower_bound：达成率分母是 diag 下界（%s），"
                       "需换成高质量实现实测的可达值后再判定"
                       % (_den.get("source") or "achievable"))

    _ceil = view.get("ceiling") or {}
    max_tf, ckind = _f(_ceil.get("max_tf")), str(_ceil.get("kind") or "")
    upgrade, cnote = str(_ceil.get("upgrade_path") or ""), \
        str(_ceil.get("note") or "")
    targets = {x["key"]: x["target"] for x in metrics}
    actual = {x["key"]: x["actual"] for x in metrics}
    return {
        "card": card.name,
        "status": ("ok" if not unknown else
                   ("unknown" if verdict == "unknown" else "partial")),
        "bound": str(roof.get("bound") or ""),
        "binding": str(view.get("binding")
                       or roof.get("binding") or ""),
        "m": m,
        "shape": shape_name or (roof.get("shape") if isinstance(roof.get("shape"), str)
                                else ""),
        "targets": targets,
        "actual": actual,
        "metrics": metrics,
        "met": met, "short": short, "unknown_metrics": unknown_metrics,
        "achieved_tf": a_tf, "achievable_tf": ach_tf, "peak_tf": peak_tf,
        "achievable_basis": (_den.get("source") or _den.get("basis")),
        "denominator_quality": _den.get("quality"),
        "denominator": {k: _den.get(k) for k in
                        ("tf", "source", "path", "basis", "quality",
                         "policy_rank")},
        "denominator_policy_id": view.get("policy_id"),
        "headroom": _f(view.get("headroom")),
        "ceiling_tf": max_tf, "ceiling_kind": ckind,
        "upgrade_path": upgrade, "ceiling_note": cnote,
        "ceiling": {"hit": bool(hit), "why": why,
                    "max_tf": max_tf, "source": _ceil.get("source") or ""},
        "view_status": view.get("status"),
        "view_consistent": view.get("consistent"),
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


def _sync_achieved_from_counts(roof, roof_p, new_us, ms, tag, ts, *, card=None) -> dict:
    """没有线性缩放参考点时，**直接从 mmas/flops 算** achieved_tf 并落盘。

    为什么需要（2026-12-05）：`sync_achieved_from_ledger` 依赖
    `ceiling.measured_clean_2026_12_05.layer_us` 这个固化参考点，而多数卡
    的 roofline 没有它 ⇒ 返回 `no-ref` ⇒ `achieved_tf` 永远是 None ⇒
    perf gate 的主判据 `achieved_ratio` 恒 unknown（实测 op-flash-mla）。

    `mmas × 8192 FLOP / 实测秒 / 1e12` 不依赖任何历史参考值，
    只依赖「这条记录的 FLOP 数」和「实测耗时」两个独立事实。
    **但两个事实必须同范围**（P0-A/ADR-001，2026-12-06）：模型的 FLOPs 可能
    只覆盖一个段（如 MoE 的 gemm1），而账本 `cand_ms` 是整层耗时 —— 除出来的
    54.73 既不是段 TF 也不是整层 TF，还和 `ceiling.measured_tf=89.67` 打架。
    所以：卡片声明了 measured_us（与 FLOPs 同范围）而账本耗时与它差 >10% 时，
    **拒绝同步**（`scope-mismatch`，不写盘），achieved 由 `roofline_view` 用
    同范围实测重算。
    """
    import json as _j
    mm = _f((roof.get("result") or {}).get("mmas"))
    fl = _f(roof.get("flops")) or _f((roof.get("result") or {}).get("flops"))
    sec = new_us / 1e6
    if not sec:
        return {"status": "no-ref"}
    # ★ 范围守卫（ADR-001）：不允许「段 FLOPs ÷ 整层账本耗时」
    _flop = fl if fl is not None else (mm * 8192.0 if mm else None)
    if card is not None and _flop is not None:
        _inputs = _inputs_doc(card)
        _shape = _view_shape(roof, _inputs)
        _declared_us, _src = _pick_measured_us(_inputs, _shape)
        if (_declared_us and
                abs(new_us - _declared_us) / _declared_us > 0.10):
            return {
                "status": "scope-mismatch",
                "reason": ("账本耗时 %.1f µs 与 roofline_inputs 声明的 "
                           "measured_us %.1f µs 差 %.0f%%，不是同一测量范围；"
                           "拒绝用整层耗时除段 FLOPs（会造出不一致的 "
                           "achieved_tf，ADR-001 的 54.73 就是这种值）"
                           % (new_us, _declared_us,
                              abs(new_us - _declared_us) / _declared_us * 100.0)),
                "declared_measured_us": _declared_us,
                "declared_source": _src,
                "ledger_us": new_us,
            }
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
            return _sync_achieved_from_counts(roof, roof_p, new_us, ms, tag, ts,
                                              card=card)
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
    except Exception as e:                               # noqa: BLE001
        # ★ C 类 #43（P2-C）：achieved_tf 从账本同步失败 → 原来静默仍用旧值
        #   放行（数字口径可能过期）。开关开时显式告警；判据照旧用旧值。
        _failclosed_warn(
            "perf_targets.gate",
            "achieved_tf 账本同步失败（%s: %s）—— 仍按旧 achieved_tf 判据，"
            "数字口径可能过期" % (type(e).__name__, e))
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
           "STOP_REASONS", "DENOMINATOR_POLICY", "DENOMINATOR_FALLBACK",
           "BINDING_VALUES", "VIEW_TOL", "denominator_policy", "roofline_view",
           "evaluate", "gate", "headline", "notes",
           "gap_text", "brief", "describe"]
