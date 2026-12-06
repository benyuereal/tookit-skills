#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

SHADOW_MODE = True

POLICY_ID = "P1-A/stop-policy-v0"

_HERE = Path(__file__).resolve().parent          # Plugins/ops/pipeline
_OPS = _HERE.parent                              # Plugins/ops
_ENGINE = _OPS / "engine"
_HOOKS = _OPS / "hooks"

_HARNESS_BUDGET_FALLBACK_S = 1800

STOP_REASONS = ("none", "achieved", "budget", "stagnation",
                "all_directions_dead", "blocked")

STOP_ACTIONS = ("continue", "finish", "goto_route", "blocked")

DIRECTIVES = (
    "continue", "next_candidate", "change_route", "change_language",
    "change_algorithm", "run_engine_first", "collect_evidence",
    "wrap_up", "deliver", "sediment", "finish",
)

_SOURCES: dict[str, Any] | None = None

def _load_module(name: str, path: Path):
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
        "achieved_ratio_target": float(src["perf_targets"].ACHIEVED_RATIO_TARGET),
        "bandwidth_util_max": float(tiers[32]),
        "compute_util_max": float(src["opt_matrix"]._COMPUTE_CEILING),
        "max_direction_refutes": int(src["loop"].MAX_DIRECTION_REFUTES),
        "budget_wall_s": float(budget_s),
        "stagnation_rounds": int(src["escalation"].NOGAIN_STREAK),
        "tolerance": float(src["perf_targets"].TOL),
        "budget_gate_ratio": float(src["ops_gate"].BUDGET_GATE_RATIO),
        "budget_warn_ratio": float(src["ops_gate"].BUDGET_WARN_RATIO),
    }

THRESHOLDS: dict[str, float] = _build_thresholds()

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

    achieved_ratio: float | None = None      # achieved_tf / achievable_tf
    perf_verdict: str = ""                   # perf_targets 原样：met|short|ceiling|unknown
    ceiling_hit: bool = False                # opt_matrix.at_physical_ceiling / perf_targets.ceiling
    ceiling_why: str = ""
    bw_util: float | None = None             # 带宽利用率（仅当调用方没有 ceiling 结论时兜底）
    compute_util: float | None = None        # 算力利用率（同上）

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

    budget_s: float | None = None            # 总预算（秒）
    remain_s: float | None = None            # 剩余预算（秒）
    remain_ratio: float | None = None        # 剩余比例（0..1）
    records: int | None = None               # 本轮账本记录条数（预算门判据）

    stagnation_rounds: int = 0               # 同层连续 REJECTED_NO_GAIN 次数

    shape: str = ""
    stage: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "StopState":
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

def _judge_ceiling(st: StopState, th: Mapping[str, float],
                   warnings: list[str]) -> tuple[bool, str]:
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
    return "" if "hip" in tried else "hip"

def _single_line(text: Any) -> str:
    return " ".join(str(text or "").split())

def _result(*, stop: bool, reasons: Iterable[str], action: str,
            directive: str, directives: Iterable[str],
            target: Mapping[str, Any] | None, detail: str,
            warnings: Iterable[str], th: Mapping[str, float],
            state: StopState) -> dict[str, Any]:
    reasons = [r for r in reasons if r] or ["none"]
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

def decide(blackboard_or_dict: Any, *,
           thresholds: Mapping[str, float] | None = None) -> dict[str, Any]:
    th = dict(THRESHOLDS)
    if thresholds:
        th.update({k: v for k, v in thresholds.items() if k in th})
    st = _coerce_state(blackboard_or_dict)
    warnings: list[str] = []

    ceiling_hit, ceiling_why = _judge_ceiling(st, th, warnings)
    achieved, achieved_why = _judge_achieved(st, th, warnings)
    budget = _judge_budget(st, th, warnings)

    if ceiling_hit:
        return _result(
            stop=True, reasons=["blocked"], action="finish",
            directive="deliver",
            directives=["deliver"],
            target={"level": st.level, "language": st.language},
            detail="物理触顶：%s ⇒ 收尾（交付已有最好成绩 / 沉淀），不再晋级"
                   % ceiling_why,
            warnings=warnings, th=th, state=st)

    if achieved:
        return _result(
            stop=True, reasons=["achieved"], action="finish",
            directive="finish", directives=["finish"],
            target={"level": st.level, "language": st.language},
            detail="达标：%s ⇒ 可以收工（先交付再沉淀）" % achieved_why,
            warnings=warnings, th=th, state=st)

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

    _tried_langs = set(st.languages_tried)
    if st.language:
        _tried_langs.add(st.language)
    if st.required_language and st.required_language not in _tried_langs:
        directives.append("change_language")
        target["language"] = st.required_language
        detail_bits.append(
            "语言硬标准命中 ⇒ 换语言到 %s（escalation.required_language；"
            "不是建议，是硬标准）" % st.required_language)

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

    return _result(
        stop=False, reasons=["none"], action="continue",
        directive="continue", directives=["continue"],
        target={"level": st.level, "language": st.language},
        detail="未命中任何停判据 ⇒ 继续当前路线",
        warnings=warnings, th=th, state=st)

def to_blackboard_stop(decision: Mapping[str, Any]) -> dict[str, Any]:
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
    state = "停止" if decision.get("stop") else "继续"
    return ("停止判据  %s（reason=%s，directive=%s）— %s"
            % (state, decision.get("reason"),
               decision.get("directive"), decision.get("detail")))

__all__ = [
    "SHADOW_MODE", "POLICY_ID", "STOP_REASONS", "STOP_ACTIONS", "DIRECTIVES",
    "THRESHOLDS", "THRESHOLD_SOURCES", "StopState", "decide",
    "to_blackboard_stop", "render_line",
]
