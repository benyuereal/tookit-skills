# -*- coding: utf-8 -*-
"""
层级/路由判定：P0-P4 层级、escalation 路由、HIP 脚手架、候选排序。
"""
from __future__ import annotations

from pathlib import Path

from plan.common import (HIP_MAX_RATIO,
    LEVEL_NOGAIN_STREAK,
    LEVEL_ORDER,
    _ENGINE_DIR,
    _load)



def _level_of(cand) -> str:
    _e = _load("escalation")
    if _e is not None:
        return _e.level_of(cand)
    lv = str((cand or {}).get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _level_rank(cand) -> int:
    _e = _load("escalation")
    if _e is not None:
        return _e.level_rank(cand)
    lv = _level_of(cand)
    return LEVEL_ORDER.index(lv) if lv else len(LEVEL_ORDER)


def _level_nogain_streak(recs, level: str) -> int:
    """该层**最近连续**几条 REJECTED_NO_GAIN（从新到旧数，遇到非 NO_GAIN 就停）。

    只数 `REJECTED_NO_GAIN`：`INCONCLUSIVE` 是「没测准」不是「试过没用」，
    `ACCEPTED_*` 说明该层有效。判据写窄是为了不会「一层只试了 2 次没测准就被判死」。
    记录的层优先用记录自己的 `level` 字段（B2 已写入），没有再从候选继承 —— 不猜。
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.nogain_streak(recs, level)
    n = 0
    for r in reversed(list(recs or [])):
        if not isinstance(r, dict):
            continue
        rl = str(r.get("level") or "").strip().upper()
        if not rl:
            continue
        if rl != level:
            continue
        if str(r.get("decision") or "") == "REJECTED_NO_GAIN":
            n += 1
            if n >= LEVEL_NOGAIN_STREAK:
                return n
        else:
            break
    return n


def _level_exhausted(recs, level: str) -> bool:
    _e = _load("escalation")
    if _e is not None:
        return _e.level_exhausted(recs, level)
    return _level_nogain_streak(recs, level) >= LEVEL_NOGAIN_STREAK


def _level_done(card, recs, level: str, doc=None) -> bool:
    if not level:
        return False
    _e = _load("escalation")
    if _e is None:
        return _level_exhausted(recs, level)
    cand_doc = doc if isinstance(doc, dict) else card
    return bool(_e.level_spent(recs, cand_doc, level)[0])


def _route_snapshot(card) -> dict:
    _e = _load("escalation")
    if _e is None:
        return {}
    return _e.route_level(card) or {}


def _route_detail(route) -> dict:
    if not isinstance(route, dict):
        route = {}
    fallback = []
    for item in (route.get("fallback") or []):
        if isinstance(item, dict):
            fallback.append({"level": str(item.get("level") or ""),
                             "why": str(item.get("why") or "")})
    return {"level": str(route.get("level") or ""),
            "preferred": str(route.get("preferred") or ""),
            "reason": str(route.get("reason") or ""),
            "allowed_dirs": [str(x) for x in (route.get("allowed_dirs") or [])],
            "fallback": fallback}


def _route_kind(route) -> str:
    if not isinstance(route, dict):
        return "unknown"
    bn = route.get("bottleneck")
    if not isinstance(bn, dict):
        return "unknown"
    return str(bn.get("kind") or "unknown")


def _route_level(route) -> str:
    if not isinstance(route, dict):
        return ""
    lv = str(route.get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _below_route(cand, req: str) -> bool:
    if not req or req not in LEVEL_ORDER:
        return False
    lv = _level_of(cand)
    return bool(lv) and LEVEL_ORDER.index(lv) < LEVEL_ORDER.index(req)


def _is_p0_swap_cand(cand) -> bool:
    return (str((cand or {}).get("level") or "").upper() == "P0"
            and (str((cand or {}).get("direction") or "") == "swap-library"
                 or bool(str((cand or {}).get("library") or "").strip())))


def _hip_scaffold(card) -> dict:
    card = Path(str(card))
    out = {}
    # 源码：优先 kernels/*.cpp|*.hip，其次 dev/*.hip
    for pat in ("kernels/*.cpp", "kernels/*.hip", "kernels/*.cu", "dev/*.hip"):
        hits = sorted(p for p in card.glob(pat) if p.is_file())
        if hits:
            out["kernel_file"] = str(hits[0].relative_to(card))
            break
    if (card / "kernels" / "build.sh").is_file():
        out["build"] = "bash kernels/build.sh"
    # 变体：只认已在 _common.VARIANTS 里注册的 HIP 变体
    try:
        mod = _load("backends")
        impl = mod.implemented_variants(card) if mod is not None else set()
    except Exception:                                    # noqa: BLE001
        impl = set()
    for cand in ("impl-hip-native", "hip-glm-maxn32", "hip-glm"):
        if cand in impl:
            out["variant"] = cand
            break
    return out


def _hip_delivered(card) -> bool:
    card = Path(str(card))
    try:
        text = (card / "kernels" / "moe_ops.cpp").read_text(
            encoding="utf-8", errors="replace")
        if "TODO(agent)" not in text:
            return True
    except OSError:
        pass
    try:
        # `dev/` 也算：op-flash-mla 的手写 HIP 就在 dev/*.hip（不在 kernels/）。
        # 只扫 kernels/ 会把「已有真 HIP 产物」误判成「没有」⇒ 反复派 implement。
        _hip_dirs = [card / "kernels", card / "dev"]
        _cands = []
        for _d in _hip_dirs:
            for _pat in ("*.cpp", "*.hip", "*.cu"):
                _cands.extend(_d.glob(_pat))
        for p in _cands:
            try:
                t = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "TODO(agent)" not in t and ("hip_" in t or "__global__" in t):
                return True
    except OSError:
        pass
    # ★ attempt-38 教训：非 BROKEN 但 19.55ms = 124x base 的朴素版也算「交付」
    #   → agent 机械交朴素实现就收工。HIP 交付要求性能 <= 1.5x base。
    best = None
    try:
        for f in (card / "runs" / "loop").glob("*.jsonl"):
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if '"impl-hip-native"' not in ln:
                    continue
                try:
                    r = __import__("json").loads(ln)
                except ValueError:
                    continue
                _dec = str(r.get("decision") or "")
                if _dec in ("", "ERROR") or "BROKEN" in _dec:
                    continue
                try:
                    c = float(r.get("cand_ms")); b = float(r.get("base_ms"))
                except (TypeError, ValueError):
                    continue
                if b > 0:
                    best = (c / b) if best is None else min(best, c / b)
    except OSError:
        pass
    return best is not None and best <= HIP_MAX_RATIO


def ctx_engine_path() -> str:
    """本引擎 loop.py 的绝对路径（快速公路命令要用，agent 复制即跑）。"""
    return str(_ENGINE_DIR / "loop.py")


def _candidate_sort_key(cand, recs, base_priority=None, req=None,
                        level_done=None):
    lv = _level_of(cand)
    if level_done is not None:
        done = level_done(lv) if lv else False
    else:
        done = _level_exhausted(recs, lv) if lv else False
    pri = cand.get("priority", 99)
    if base_priority is not None:
        pri = base_priority
    return (1 if _below_route(cand, req) else 0,
            1 if done else 0,
            _level_rank(cand), pri)


def _skip_level_note(pool, chosen, recs, all_cands=None, req=None,
                     level_done=None, route_note="") -> str:
    lv = _level_of(chosen)
    if not lv:
        return ""
    rank = _level_rank(chosen)
    universe = list(all_cands or pool or [])
    lower = [c for c in universe
             if c is not chosen and _level_of(c) and _level_rank(c) < rank]
    if not lower:
        return ""

    def _done(level: str) -> bool:
        if level_done is not None:
            return bool(level_done(level))
        return _level_exhausted(recs, level)

    by_level = {}
    for c in lower:
        by_level.setdefault(_level_of(c), []).append(c)
    parts = []
    # 路由有意跳过的层合并成一条（逐层重复 reason 会把 why 撑得读不完）
    _route_skipped = [l for l in LEVEL_ORDER if l in by_level and req
                      and _below_route(by_level[l][0], req)]
    if _route_skipped:
        parts.append("跳过 %s（低于瓶颈路由层 %s，run 的强制门会拒）%s"
                     % (", ".join(_route_skipped), req,
                        ("：" + route_note) if route_note else ""))
    for l in LEVEL_ORDER:
        if l not in by_level or l in _route_skipped:
            continue
        cs = by_level[l]
        if _done(l):
            why = "该层已走完（候选池耗尽/连续 NO_GAIN，判据同 run 的强制门）"
        elif all(c in (pool or []) for c in cs):
            why = "待实现（下一条会先做它）"
        else:
            why = "候选已实现，跑实验分支会先跑它"
        parts.append("跳过 %s（%s）" % (l, why))
    return ("；" + "；".join(parts)) if parts else ""


def _other_workable(pool, rejected) -> bool:
    rid = {id(c) for c, _ in (rejected or [])}
    return any(id(c) not in rid for c in (pool or []))
