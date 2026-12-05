#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stop_policy —— 停止判定的**唯一策略**（P1-A，影子模式）。

## 状态：影子，不接入

本模块是**纯新增**，P1-A 阶段没有任何运行时路径调用它（``SHADOW_MODE = True``）。
它把现在散在 4 处的判停逻辑收成一个函数，并接受对账测试：

| # | 现有判停点 | 现有实现 | 本模块对应的输入字段 |
|---|---|---|---|
| 1 | 性能目标 | ``engine/perf_targets.py::evaluate/gate``（verdict ``met/short/ceiling/unknown``）| ``perf_verdict`` / ``achieved_ratio`` / ``ceiling_hit`` |
| 2 | 晋升/方向 | ``engine/escalation.py::escalation_report``（E1–E7、``physical_ceiling``、``route``）| ``required_language`` / ``route_level`` / ``route_axis`` / ``all_directions_dead`` / ``direction_refutes`` |
| 3 | Stop 门 | ``hooks/ops_stop.py::_perf_gate_reason``（``short`` 不许收工）| ``perf_verdict``（同 1，门只拦 ``short``）|
| 4 | 预算 | ``hooks/ops_gate.py::_budget_state/_budget_gate`` + harness ``--budget`` | ``remain_ratio`` / ``records`` / ``budget_s`` |

替换顺序与接入点见 ``updates/handoff/P1-A-NOTES.md``。

## 阈值：引用现有代码常量，不重写

``THRESHOLDS`` 在 import 时**按路径加载** engine/hooks 模块、读取那里的常量
（仓库架构本来就是「按路径加载」，见 ``engine/__init__.py`` 的说明）；
``THRESHOLD_SOURCES`` 记录每个值的出处（文件 + 常量名 + 行号）。
读不到引擎模块 → **直接 ImportError**（宁可炸，也不许悄悄漂移成第二套阈值）。

唯一的跨仓引用是 ``budget_wall_s``：harness 的 ``--budget`` 默认值
（``/workspace/toolkit-opbench/harness/launch.py``）。找不到 harness 时退到
``_HARNESS_BUDGET_FALLBACK_S``，并在 ``THRESHOLD_SOURCES`` 里标 ``fallback``。

## 纯函数

``decide()`` **不读文件、不读环境、不 print**：输入全部由调用方给
（``StopState`` / dict / P0-D ``Blackboard``），输出 ``dict`` 可 JSON 往返。
唯一「读」发生在 import 期的常量加载（模块源码，不是卡/账本数据）。

## 动作映射（不是「只 stop」）

返回值同时给两层动作：

- ``action``：P0-D ``blackboard.STOP_ACTIONS`` 的四值之一
  （``continue`` / ``finish`` / ``goto_route`` / ``blocked``），可直接写进
  ``Blackboard.stop``；P0-D 校验器要求「不停 ⇒ action=continue」，所以它很粗。
- ``directive``：本模块的细粒度动作，**不是 stop 的同义词**：
  ``change_route``（改路线，缺省 P0 兜底换库）/ ``change_language``（换语言）/
  ``change_algorithm``（换算法，P4）/ ``next_candidate``（换候选）/
  ``run_engine_first``（先跑引擎拿收据）/ ``deliver`` / ``sediment`` /
  ``finish`` / ``wrap_up`` / ``collect_evidence`` / ``continue``。
  ``directives`` 给出全部适用项（有序），``target`` 给出目标 P 层/语言。

## 优先级（写死并测试）

``触顶 > 达标 > 预算耗尽 > 全方向封 > 停滞 > 方向预算用尽 > 继续``
（预算「将尽」不判停，只给 ``run_engine_first`` / ``wrap_up`` 提示）。
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

#: 影子模式标记：本模块不接入任何现有调用路径（P1-A 交付物是「对账」，不是「生效」）。
SHADOW_MODE = True

#: 策略版本（写进返回值，便于对账报告引用）。
POLICY_ID = "P1-A/stop-policy-v0"

_HERE = Path(__file__).resolve().parent          # Plugins/ops/pipeline
_OPS = _HERE.parent                              # Plugins/ops
_ENGINE = _OPS / "engine"
_HOOKS = _OPS / "hooks"

#: harness 不可读时的兜底预算（秒）。来源：toolkit-opbench/harness/launch.py
#: ``--budget`` 的默认值；只在跨仓文件缺失时使用，并在出处里标 fallback。
_HARNESS_BUDGET_FALLBACK_S = 1800

#: 规范停止原因（与 ``pipeline/blackboard.py::STOP_REASONS`` 同词表）。
STOP_REASONS = ("none", "achieved", "budget", "stagnation",
                "all_directions_dead", "blocked")

#: 规范停止动作（与 ``pipeline/blackboard.py::STOP_ACTIONS`` 同词表）。
STOP_ACTIONS = ("continue", "finish", "goto_route", "blocked")

#: 细粒度动作（``directive`` 的取值域；不是 stop 的同义词）。
DIRECTIVES = (
    "continue", "next_candidate", "change_route", "change_language",
    "change_algorithm", "run_engine_first", "collect_evidence",
    "wrap_up", "deliver", "sediment", "finish",
)


# ══════════════════════════════════════════════════════════════════
# 常量出处：按路径加载 engine/hooks（仓库既有加载方式）
# ══════════════════════════════════════════════════════════════════
_SOURCES: dict[str, Any] | None = None


def _load_module(name: str, path: Path):
    """按路径加载模块（不依赖 ``Plugins/ops`` 是不是包）。

    注册进 ``sys.modules`` 时加 ``_stop_policy_`` 前缀，避免与测试/钩子用别的
    名字重复加载同一文件时互相覆盖。
    """
    key = "_stop_policy_" + name
    cached = sys.modules.get(key)
    if cached is not None:
        return cached
    if not path.is_file():
        raise ImportError(
            "stop_policy 的阈值出处缺失：%s（阈值必须引用现有代码常量，"
            "不许在本模块重写一套）" % path)
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None or spec.loader is None:              # pragma: no cover
        raise ImportError("无法加载阈值出处模块：%s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def _sources() -> dict[str, Any]:
    """懒加载阈值出处的模块（import stop_policy 时加载一次并缓存）。"""
    global _SOURCES
    if _SOURCES is None:
        _SOURCES = {
            "perf_targets": _load_module("perf_targets", _ENGINE / "perf_targets.py"),
            "opt_matrix": _load_module("opt_matrix", _ENGINE / "opt_matrix.py"),
            "escalation": _load_module("escalation", _ENGINE / "escalation.py"),
            "loop": _load_module("loop", _ENGINE / "loop.py"),
            "ops_gate": _load_module("ops_gate", _HOOKS / "ops_gate.py"),
        }
    return _SOURCES


_BUDGET_RX = re.compile(r'"--budget"\s*,\s*type=int\s*,\s*default=(\d+)')


def _harness_budget_default() -> tuple[int, str]:
    """harness ``--budget`` 默认值（跨仓引用）。返回 ``(秒, 出处)``。"""
    cands: list[Path] = []
    env_h = os.environ.get("OPBENCH_HARNESS") or ""
    if env_h:
        cands += [Path(env_h) / "harness" / "launch.py", Path(env_h) / "launch.py"]
    try:
        repo = _OPS.parents[1]                      # <repo>/Plugins/ops → <repo>
        cands.append(repo.parent / "toolkit-opbench" / "harness" / "launch.py")
    except IndexError:                              # pragma: no cover
        pass
    cands.append(Path("/workspace/toolkit-opbench/harness/launch.py"))
    for path in cands:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = _BUDGET_RX.search(text)
        if m:
            return int(m.group(1)), "%s:argparse --budget default" % path
    return (_HARNESS_BUDGET_FALLBACK_S,
            "fallback：harness --budget 默认值 %ds（跨仓文件未找到）"
            % _HARNESS_BUDGET_FALLBACK_S)


def _build_thresholds() -> dict[str, float]:
    src = _sources()
    tiers = dict(getattr(src["opt_matrix"], "_DEFAULT_BW_TIERS"))
    budget_s, _ = _harness_budget_default()
    return {
        # 达成率目标：离「同形状实测可达」还差 30% 以内即可收工。
        "achieved_ratio_target": float(src["perf_targets"].ACHIEVED_RATIO_TARGET),
        # 带宽静态上限：opt_matrix 分档表里 M=32 档（0.85）；**实际判据按
        # opt_matrix.bw_ceiling_for_m(M) 分档**，这里只是「调用方没给 ceiling 结论
        # 时的静态兜底上限」。
        "bandwidth_util_max": float(tiers[32]),
        # 算力（TC/FFMA）利用率上限：opt_matrix._COMPUTE_CEILING。
        "compute_util_max": float(src["opt_matrix"]._COMPUTE_CEILING),
        # 同一方向被机制性证伪 N 次 ⇒ 封方向（stalled 不计）。
        "max_direction_refutes": int(src["loop"].MAX_DIRECTION_REFUTES),
        # 总预算兜底（harness --budget 默认值）。
        "budget_wall_s": float(budget_s),
        # 同层连续 N 次 REJECTED_NO_GAIN ⇒ 该层停滞（escalation.NOGAIN_STREAK）。
        "stagnation_rounds": int(src["escalation"].NOGAIN_STREAK),
        # 判定容差（perf_targets.TOL，0.5pt）。
        "tolerance": float(src["perf_targets"].TOL),
        # 预算门比例（ops_gate：剩余 <50% 且账本 0 条 ⇒ 拦长命令；<60% ⇒ 告警）。
        "budget_gate_ratio": float(src["ops_gate"].BUDGET_GATE_RATIO),
        "budget_warn_ratio": float(src["ops_gate"].BUDGET_WARN_RATIO),
    }


#: 唯一阈值表（值是 import 时从现有常量读出来的，不是手抄的）。
THRESHOLDS: dict[str, float] = _build_thresholds()

#: 每个阈值的出处（人工核对用；与 THRESHOLDS 同键）。
THRESHOLD_SOURCES: dict[str, dict[str, str]] = {
    "achieved_ratio_target": {
        "source": "Plugins/ops/engine/perf_targets.py:98 ACHIEVED_RATIO_TARGET",
        "why": "达成率主判据的目标值；0.70 表示离同形状实测可达差 30% 以内算达标",
    },
    "bandwidth_util_max": {
        "source": "Plugins/ops/engine/opt_matrix.py:57 _DEFAULT_BW_TIERS（M=32 档 0.85）",
        "why": "带宽静态上限；真实判据按 M 分档 bw_ceiling_for_m(M)，本值只做兜底",
    },
    "compute_util_max": {
        "source": "Plugins/ops/engine/opt_matrix.py:52 _COMPUTE_CEILING",
        "why": "TC/FFMA 算力利用率上限；超过即判物理触顶",
    },
    "max_direction_refutes": {
        "source": "Plugins/ops/engine/loop.py:71 MAX_DIRECTION_REFUTES",
        "why": "同一方向被机制性证伪 N 次即封方向（stalled 不计）",
    },
    "budget_wall_s": {
        "source": "toolkit-opbench/harness/launch.py:3281 --budget default（跨仓引用）",
        "why": "没有 harness 注入时的总预算兜底；引擎实际读 OPBENCH_BUDGET_S",
    },
    "stagnation_rounds": {
        "source": "Plugins/ops/engine/escalation.py:134 NOGAIN_STREAK",
        "why": "同层连续 NO_GAIN 次数达到该值 ⇒ 判停滞（该层走完）",
    },
    "tolerance": {
        "source": "Plugins/ops/engine/perf_targets.py:93 TOL",
        "why": "达标判定容差（比例）；0.5pt 内不判未达标",
    },
    "budget_gate_ratio": {
        "source": "Plugins/ops/hooks/ops_gate.py:436 BUDGET_GATE_RATIO",
        "why": "剩余预算低于该比例且账本 0 条 ⇒ 拦长命令（L4 进度门）",
    },
    "budget_warn_ratio": {
        "source": "Plugins/ops/hooks/ops_gate.py:438 BUDGET_WARN_RATIO",
        "why": "剩余预算低于该比例 ⇒ 只告警不收工",
    },
}


# ══════════════════════════════════════════════════════════════════
# 输入：判停信号快照
# ══════════════════════════════════════════════════════════════════
def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool:
    return bool(value) if value is not None else False


def _as_names(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    try:
        return tuple(str(x) for x in value if str(x))
    except TypeError:
        return ()


@dataclass(frozen=True)
class StopState:
    """判停**输入信号**快照（不是 P0-D ``blackboard.StopState`` 的结果结构）。

    两个同名类的分工：
    - 本类 = 输入（由调用方从引擎产物/黑板里抽出来）；
    - ``pipeline.blackboard.StopState`` = 输出（本模块的 ``decide()`` 结果经
      ``to_blackboard_stop()`` 映射成它，写进 Blackboard.stop）。

    所有字段缺省 None/0/""，**不许编造**；``decide()`` 对缺失数据只给
    ``collect_evidence`` 提示，不猜达标/不猜触顶。
    """

    # ── 达标 / 触顶（现有判停点 1、3）──────────────────────────────
    achieved_ratio: float | None = None      # achieved_tf / achievable_tf
    perf_verdict: str = ""                   # perf_targets 原样：met|short|ceiling|unknown
    ceiling_hit: bool = False                # opt_matrix.at_physical_ceiling / perf_targets.ceiling
    ceiling_why: str = ""
    bw_util: float | None = None             # 带宽利用率（仅当调用方没有 ceiling 结论时兜底）
    compute_util: float | None = None        # 算力利用率（同上）

    # ── 方向 / 路线 / 语言（现有判停点 2）───────────────────────────
    level: str = ""                          # 当前 P 层
    language: str = ""                       # 当前实现语言
    route_level: str = ""                    # escalation.route_level().level
    route_axis: str = "p"                    # p | language
    required_language: str = ""              # escalation_report.required_language
    direction_refutes: int = 0               # 当前方向已被机制性证伪次数
    alive_candidates: int | None = None      # 还有多少活候选
    all_directions_dead: bool = False        # 候选池全部终结（refuted/dead）
    languages_tried: tuple[str, ...] = ()    # 已试过的实现语言
    asm_needed: bool = False                 # 语言轴是否已到 asm（escalation.asm_needed）
    algorithm_tried: bool = False            # P4「换算法」是否已试过

    # ── 预算（现有判停点 4）─────────────────────────────────────────
    budget_s: float | None = None            # 总预算（秒）
    remain_s: float | None = None            # 剩余预算（秒）
    remain_ratio: float | None = None        # 剩余比例（0..1）
    records: int | None = None               # 本轮账本记录条数（预算门判据）

    # ── 停滞 ────────────────────────────────────────────────────────
    stagnation_rounds: int = 0               # 同层连续 REJECTED_NO_GAIN 次数

    # ── 元信息（只用于 detail，不参与判定）──────────────────────────
    shape: str = ""
    stage: str = ""

    # -- 构造 -------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "StopState":
        """宽松构造：未知键忽略、非法类型当 None（判停输入不该炸）。"""
        if not isinstance(raw, Mapping):
            return cls()
        known = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key in known:
            if key not in raw:
                continue
            value = raw.get(key)
            if key in ("achieved_ratio", "bw_util", "compute_util",
                       "budget_s", "remain_s", "remain_ratio"):
                kwargs[key] = _as_float(value)
            elif key in ("direction_refutes", "alive_candidates", "records",
                         "stagnation_rounds"):
                kwargs[key] = _as_int(value)
            elif key in ("ceiling_hit", "all_directions_dead", "asm_needed",
                         "algorithm_tried"):
                kwargs[key] = _as_bool(value)
            elif key == "languages_tried":
                kwargs[key] = _as_names(value)
            elif value is None:
                kwargs[key] = ""
            else:
                kwargs[key] = str(value)
        return cls(**kwargs)

    @classmethod
    def from_blackboard(cls, bb: Any) -> "StopState":
        """从 P0-D ``Blackboard`` 抽信号（只做映射，不重算；缺的就是 None）。

        ``Blackboard`` 不带预算/语言/停滞的完整信息，所以这些字段留空，
        由 P1-B/P2 接线时再补（或调用方先构造 dict 再 ``from_dict``）。
        """
        kwargs: dict[str, Any] = {"stage": str(getattr(
            getattr(bb, "stage", ""), "value", getattr(bb, "stage", "")) or "")}

        roof = getattr(bb, "roofline", None)
        if roof is not None:
            achieved = _as_float(getattr(roof, "achieved_tf", None))
            achievable = _as_float(getattr(roof, "achievable_tf", None))
            if achieved is not None and achievable:
                kwargs["achieved_ratio"] = achieved / achievable
            kwargs["bw_util"] = None
        best = getattr(bb, "best", None)
        if best is not None and getattr(best, "shape", ""):
            kwargs["shape"] = str(getattr(best, "shape"))

        cands = list(getattr(bb, "candidates", ()) or ())
        terminal = {"refuted", "dead"}
        statuses = [str(getattr(c, "status", "")) for c in cands]
        if cands:
            kwargs["alive_candidates"] = sum(
                1 for s in statuses if s not in terminal)
            kwargs["all_directions_dead"] = all(s in terminal for s in statuses)

        hist = list(getattr(bb, "history", ()) or ())
        streak = 0
        for item in reversed(hist):
            if str(getattr(item, "decision", "")) == "REJECTED":
                streak += 1
            else:
                break
        if streak:
            kwargs["stagnation_rounds"] = streak
        return cls.from_dict(kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "achieved_ratio": self.achieved_ratio,
            "perf_verdict": self.perf_verdict,
            "ceiling_hit": self.ceiling_hit,
            "ceiling_why": self.ceiling_why,
            "bw_util": self.bw_util,
            "compute_util": self.compute_util,
            "level": self.level,
            "language": self.language,
            "route_level": self.route_level,
            "route_axis": self.route_axis,
            "required_language": self.required_language,
            "direction_refutes": self.direction_refutes,
            "alive_candidates": self.alive_candidates,
            "all_directions_dead": self.all_directions_dead,
            "languages_tried": list(self.languages_tried),
            "asm_needed": self.asm_needed,
            "algorithm_tried": self.algorithm_tried,
            "budget_s": self.budget_s,
            "remain_s": self.remain_s,
            "remain_ratio": self.remain_ratio,
            "records": self.records,
            "stagnation_rounds": self.stagnation_rounds,
            "shape": self.shape,
            "stage": self.stage,
        }


def _coerce_state(raw: Any) -> StopState:
    """把 ``StopState`` / dict / P0-D ``Blackboard`` 归一成输入快照。"""
    if raw is None:
        return StopState()
    if isinstance(raw, StopState):
        return raw
    if isinstance(raw, Mapping):
        return StopState.from_dict(raw)
    if hasattr(raw, "to_dict") and hasattr(raw, "candidates"):
        return StopState.from_blackboard(raw)      # P0-D Blackboard
    raise TypeError(
        "decide() 只接受 StopState / dict / Blackboard，收到 %r" % (type(raw),))


# ══════════════════════════════════════════════════════════════════
# 判据（每个判据一个纯函数，便于单测与对账）
# ══════════════════════════════════════════════════════════════════
def _judge_ceiling(st: StopState, th: Mapping[str, float],
                   warnings: list[str]) -> tuple[bool, str]:
    """物理触顶。优先用调用方给的引擎结论；没给时用静态上限兜底。"""
    if st.ceiling_hit:
        return True, st.ceiling_why or "调用方判定物理触顶（ceiling_hit=True）"
    if st.perf_verdict == "ceiling":
        return True, "引擎 perf_targets verdict=ceiling（已到物理极限）"
    if st.bw_util is not None and st.bw_util > th["bandwidth_util_max"]:
        warnings.append(
            "带宽利用率 %.1f%% > 静态上限 %.0f%%（调用方未给 ceiling 结论；"
            "精确判据应按 opt_matrix.bw_ceiling_for_m(M) 分档）"
            % (st.bw_util * 100, th["bandwidth_util_max"] * 100))
        return True, ("带宽利用率 %.1f%% > 静态上限 %.0f%%"
                      % (st.bw_util * 100, th["bandwidth_util_max"] * 100))
    if st.compute_util is not None and st.compute_util > th["compute_util_max"]:
        warnings.append(
            "算力利用率 %.1f%% > 上限 %.0f%%（调用方未给 ceiling 结论）"
            % (st.compute_util * 100, th["compute_util_max"] * 100))
        return True, ("算力利用率 %.1f%% > 上限 %.0f%%"
                      % (st.compute_util * 100, th["compute_util_max"] * 100))
    return False, ""


def _judge_achieved(st: StopState, th: Mapping[str, float],
                    warnings: list[str]) -> tuple[bool, str]:
    """达标判定。引擎 verdict 优先（单源），缺 verdict 时用达成率+容差。"""
    target = float(th["achieved_ratio_target"])
    tol = float(th["tolerance"])
    if st.perf_verdict == "met":
        return True, "引擎 perf_targets verdict=met（硬目标全部达到）"
    if st.perf_verdict == "short":
        if st.achieved_ratio is not None and st.achieved_ratio >= target - tol:
            warnings.append(
                "数据矛盾：perf verdict=short 但 achieved_ratio=%.3f 已达标；"
                "以引擎 verdict 为准（单源），并回报 perf_targets 数据不一致"
                % st.achieved_ratio)
        return False, ""
    if st.achieved_ratio is None:
        return False, ""
    if st.achieved_ratio >= target - tol:
        return True, ("achieved/achievable=%.3f ≥ 目标 %.2f-%.3f"
                      % (st.achieved_ratio, target, tol))
    return False, ""


def _judge_budget(st: StopState, th: Mapping[str, float],
                  warnings: list[str]) -> dict[str, Any]:
    """预算状态：耗尽（判停）/ 预算门（先跑引擎）/ 将尽（只告警）。"""
    ratio = st.remain_ratio
    source = "remain_ratio"
    if ratio is None and st.remain_s is not None:
        budget = st.budget_s if st.budget_s is not None else th["budget_wall_s"]
        if budget:
            ratio = st.remain_s / float(budget)
            source = "remain_s/%s" % ("budget_s" if st.budget_s else "budget_wall_s")
    out: dict[str, Any] = {"ratio": ratio, "source": source,
                           "exhausted": False, "gate": False, "warn": False}
    if ratio is None:
        return out
    if ratio <= 0:
        out["exhausted"] = True
        return out
    if ratio < th["budget_gate_ratio"] and st.records == 0:
        out["gate"] = True
        return out
    if ratio < th["budget_warn_ratio"]:
        out["warn"] = True
    return out


def _language_plan(st: StopState) -> str:
    """全方向封时该换到哪个语言（"" = 语言轴也到顶）。

    语言序引用 ``escalation.LANG_ORDER``；``hip`` 是常规终点
    （``escalation.TERMINAL_LANGUAGE``），只有 ``asm_needed`` 才继续到 ``asm``。
    """
    try:
        order = list(_sources()["escalation"].LANG_ORDER)
        terminal = str(getattr(_sources()["escalation"], "TERMINAL_LANGUAGE",
                               "hip") or "hip")
    except Exception:                                    # noqa: BLE001
        order, terminal = ["triton", "tilelang", "hip", "asm"], "hip"
    tried = set(st.languages_tried)
    if st.language:
        tried.add(st.language)
    if st.required_language and st.required_language not in tried:
        return st.required_language
    if st.language and st.language in order:
        if st.language == terminal and not st.asm_needed:
            return ""                                    # 常规终点：不再要求换语言
        i = order.index(st.language)
        return order[i + 1] if i + 1 < len(order) else ""
    # 当前语言未知：高性能算子（GEMM/MoE）的底线是 hip，先跳它。
    return "" if "hip" in tried else "hip"


def _single_line(text: Any) -> str:
    return " ".join(str(text or "").split())


def _result(*, stop: bool, reasons: Iterable[str], action: str,
            directive: str, directives: Iterable[str],
            target: Mapping[str, Any] | None, detail: str,
            warnings: Iterable[str], th: Mapping[str, float],
            state: StopState) -> dict[str, Any]:
    reasons = [r for r in reasons if r] or ["none"]
    # 去重保序
    seen: set[str] = set()
    reasons = [r for r in reasons
               if not (r in seen or seen.add(r))]                 # type: ignore[func-returns-value]
    ds: list[str] = []
    for d in directives:
        if d and d not in ds:
            ds.append(d)
    if not ds:
        ds = [directive]
    if ds[0] != directive:
        ds.insert(0, directive)
    if stop:
        action = "finish" if action not in STOP_ACTIONS else action
        if action == "continue":
            raise AssertionError("stop=true 时 action 不能是 continue（P0-D 校验）")
    elif action != "continue":
        raise AssertionError("stop=false 时 action 必须是 continue（P0-D 校验）")
    unknown_reasons = [r for r in reasons if r not in STOP_REASONS]
    if unknown_reasons:                                  # pragma: no cover
        raise AssertionError("reason 不在 STOP_REASONS：%r" % (unknown_reasons,))
    return {
        "policy": POLICY_ID,
        "shadow": True,                     # 影子：本结果不接入任何现有路径
        "stop": bool(stop),
        "reasons": reasons,
        "reason": reasons[0],
        "action": action,
        "directive": directive,
        "directives": ds,
        "target": {"level": (target or {}).get("level"),
                   "language": (target or {}).get("language")},
        "detail": _single_line(detail),
        "warnings": [_single_line(w) for w in warnings if w],
        "thresholds": dict(th),
        "state": state.to_dict(),
    }


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════
def decide(blackboard_or_dict: Any, *,
           thresholds: Mapping[str, float] | None = None) -> dict[str, Any]:
    """算「该不该停」+「不停该干什么」（**影子**：不接入任何现有调用路径）。

    入参：
      - ``StopState``：直接给信号快照；
      - ``dict``：同 StopState 字段的部分/全部（未知键忽略）；
      - P0-D ``Blackboard``：从 roofline/candidates/history 抽能抽的信号。

    返回 dict（JSON 可往返）：
    ```python
    {"policy": "P1-A/stop-policy-v0", "shadow": True,
     "stop": bool, "reasons": [...], "reason": "...", "action": "continue|finish",
     "directive": "...", "directives": [...], "target": {"level", "language"},
     "detail": "单行", "warnings": [...], "thresholds": {...}, "state": {...}}
    ```

    优先级（见模块 docstring）：触顶 > 达标 > 预算耗尽 > 全方向封 > 停滞 >
    方向预算用尽 > 继续。「预算将尽」不判停（只给 ``wrap_up`` 提示）。
    """
    th = dict(THRESHOLDS)
    if thresholds:
        th.update({k: v for k, v in thresholds.items() if k in th})
    st = _coerce_state(blackboard_or_dict)
    warnings: list[str] = []

    ceiling_hit, ceiling_why = _judge_ceiling(st, th, warnings)
    achieved, achieved_why = _judge_achieved(st, th, warnings)
    budget = _judge_budget(st, th, warnings)

    # ① 物理触顶：最高优先（到了就收尾，不再逼继续）
    if ceiling_hit:
        return _result(
            stop=True, reasons=["blocked"], action="finish",
            directive="deliver",
            directives=["deliver"],
            target={"level": st.level, "language": st.language},
            detail="物理触顶：%s ⇒ 收尾（交付已有最好成绩 / 沉淀），不再晋级"
                   % ceiling_why,
            warnings=warnings, th=th, state=st)

    # ② 达标：可以收工
    if achieved:
        return _result(
            stop=True, reasons=["achieved"], action="finish",
            directive="finish", directives=["finish"],
            target={"level": st.level, "language": st.language},
            detail="达标：%s ⇒ 可以收工（先交付再沉淀）" % achieved_why,
            warnings=warnings, th=th, state=st)

    # ③ 预算耗尽：收尾（预算门不是「达标」，是「没时间了」）
    if budget["exhausted"]:
        ratio = budget["ratio"]
        return _result(
            stop=True, reasons=["budget"], action="finish",
            directive="deliver", directives=["deliver"],
            target={"level": st.level, "language": st.language},
            detail="预算耗尽（剩余 %s）：停止开新实验 ⇒ 收尾交付/沉淀"
                   % ("%.0f%%" % (ratio * 100) if ratio is not None else "—"),
            warnings=warnings, th=th, state=st)

    directives: list[str] = []
    reasons: list[str] = []
    target: dict[str, Any] = {"level": None, "language": None}
    detail_bits: list[str] = []

    # ③.5 预算门：剩余 <50% 且账本 0 条 → 先跑引擎拿第一条收据（L4 进度门）
    if budget["gate"]:
        directives.append("run_engine_first")
        reasons.append("budget")
        detail_bits.append(
            "剩余预算 %.0f%% 且账本 0 条 ⇒ 先把测量链路走通（loop.py run），"
            "再做大分析" % (budget["ratio"] * 100))
    elif budget["warn"]:
        directives.append("wrap_up")
        reasons.append("budget")
        detail_bits.append("剩余预算 %.0f%% ⇒ 收紧范围，别再开新方向"
                           % (budget["ratio"] * 100))

    # ③.6 语言硬标准：escalation 要求换语言（且当前没试过）⇒ 换语言
    _tried_langs = set(st.languages_tried)
    if st.language:
        _tried_langs.add(st.language)
    if st.required_language and st.required_language not in _tried_langs:
        directives.append("change_language")
        target["language"] = st.required_language
        detail_bits.append(
            "语言硬标准命中 ⇒ 换语言到 %s（escalation.required_language；"
            "不是建议，是硬标准）" % st.required_language)

    # ④ 全部方向封：换语言 → 换算法 → 真到顶才停
    if st.all_directions_dead:
        language = _language_plan(st)
        if language:
            directives.append("change_language")
            reasons.append("all_directions_dead")
            target["language"] = language
            detail_bits.append(
                "P 层候选全部终结 ⇒ 换语言（%s；硬标准命中，不是建议）"
                % language)
        elif not st.algorithm_tried:
            directives.append("change_algorithm")
            reasons.append("all_directions_dead")
            target["level"] = "P4"
            detail_bits.append(
                "P 层候选全部终结且语言轴到顶（当前 %s）⇒ 换算法（P4）"
                % (st.language or "未知"))
        else:
            return _result(
                stop=True, reasons=["all_directions_dead"], action="finish",
                directive="sediment", directives=["sediment"],
                target={"level": st.route_level or st.level,
                        "language": st.language},
                detail="P 层全部终结、语言轴到顶、P4 也试过 ⇒ 方向全封，"
                       "收尾沉淀（把已证伪的东西写回卡）",
                warnings=warnings, th=th, state=st)

    # ⑤ 停滞：同层连续 NO_GAIN 达到阈值 ⇒ 改路线（缺省 P0 兜底换库）
    if st.stagnation_rounds >= th["stagnation_rounds"]:
        route = st.route_level
        if not route or route == st.level:
            route = "P0"     # 同层已走完 ⇒ P0 兜底（换库/换实现栈）
        directives.append("change_route")
        reasons.append("stagnation")
        target["level"] = route
        detail_bits.append(
            "同层连续 %d 次无进展（阈值 %d）⇒ 改路线到 %s"
            % (st.stagnation_rounds, int(th["stagnation_rounds"]), route))

    # ⑥ 方向预算用尽：该方向已封，换下一条候选（不是收工）
    if (not st.all_directions_dead
            and st.direction_refutes >= th["max_direction_refutes"]
            and (st.alive_candidates is None or st.alive_candidates > 0)):
        directives.append("next_candidate")
        detail_bits.append(
            "该方向已被机制性证伪 %d 次（阈值 %d）⇒ 方向已封，换下一条候选"
            % (st.direction_refutes, int(th["max_direction_refutes"])))

    if directives:
        if reasons and reasons[0] == "budget" and "run_engine_first" in directives:
            pass
        return _result(
            stop=False, reasons=reasons, action="continue",
            directive=directives[0], directives=directives,
            target=target,
            detail="；".join(detail_bits) or "继续当前路线",
            warnings=warnings, th=th, state=st)

    # ⑦ 缺数据：不猜达标，先补证据
    if st.achieved_ratio is None and st.perf_verdict in ("", "unknown"):
        warnings.append(
            "缺达成率数据（achieved_ratio/perf_verdict 都没给）⇒ 判不了达标，"
            "先补测量/derive，不要猜")
        return _result(
            stop=False, reasons=["none"], action="continue",
            directive="collect_evidence", directives=["collect_evidence"],
            target={"level": st.level, "language": st.language},
            detail="缺达成率数据 ⇒ 先补测量/derive（不猜达标，也不猜触顶）",
            warnings=warnings, th=th, state=st)

    # ⑧ 继续（本轮没到任何停/换条件）
    return _result(
        stop=False, reasons=["none"], action="continue",
        directive="continue", directives=["continue"],
        target={"level": st.level, "language": st.language},
        detail="未命中任何停判据 ⇒ 继续当前路线",
        warnings=warnings, th=th, state=st)


# ══════════════════════════════════════════════════════════════════
# 与 P0-D Blackboard 的桥（只做映射，不写黑板；影子阶段没人调用）
# ══════════════════════════════════════════════════════════════════
def to_blackboard_stop(decision: Mapping[str, Any]) -> dict[str, Any]:
    """把 ``decide()`` 结果映射成 P0-D ``blackboard.StopState`` 的字段 dict。

    注意：P0-D 校验器要求「不停 ⇒ action=continue」，而细粒度动作在
    ``directive``（例如 ``change_language``）里 —— 所以这里只映射
    ``should_stop/reason/action/detail``，别把 directive 塞进 action。
    """
    stop = bool(decision.get("stop"))
    reason = str(decision.get("reason") or "none")
    if reason not in STOP_REASONS:                       # pragma: no cover
        reason = "none"
    action = str(decision.get("action") or ("finish" if stop else "continue"))
    if stop:
        action = "finish" if action not in ("finish", "goto_route", "blocked") \
            else action
    else:
        action = "continue"
    return {
        "should_stop": stop,
        "reason": reason,
        "action": action,
        "detail": _single_line(decision.get("detail")),
    }


def render_line(decision: Mapping[str, Any]) -> str:
    """一行给 brief/status 用（P1-B 接线时用；影子阶段只测试用）。"""
    state = "停止" if decision.get("stop") else "继续"
    return ("停止判据  %s（reason=%s，directive=%s）— %s"
            % (state, decision.get("reason"),
               decision.get("directive"), decision.get("detail")))


__all__ = [
    "SHADOW_MODE", "POLICY_ID", "STOP_REASONS", "STOP_ACTIONS", "DIRECTIVES",
    "THRESHOLDS", "THRESHOLD_SOURCES", "StopState", "decide",
    "to_blackboard_stop", "render_line",
]
