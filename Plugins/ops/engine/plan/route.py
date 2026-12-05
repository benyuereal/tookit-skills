# -*- coding: utf-8 -*-
"""层级/路由判定：P0-P4 层级、escalation 路由、HIP 脚手架、候选排序。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

from pathlib import Path

from plan.common import (HIP_MAX_RATIO,
    LEVEL_NOGAIN_STREAK,
    LEVEL_ORDER,
    _ENGINE_DIR,
    _load)



def _level_of(cand) -> str:
    """候选的优化层。**没标就返回 ""**，绝不猜。

    实现委托 `engine/escalation.py` —— 单点定义。
    （两份实现的下场见 `class_members` 漂移事故：一处改了另一处没改 → P3/P4 断链）
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.level_of(cand)
    lv = str((cand or {}).get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _level_rank(cand) -> int:
    """P0=0 < P1=1 … < P4=4；**没标层排最后**（不是排最前）。委托 escalation。"""
    _e = _load("escalation")
    if _e is not None:
        return _e.level_rank(cand)
    lv = _level_of(cand)
    return LEVEL_ORDER.index(lv) if lv else len(LEVEL_ORDER)


def _level_nogain_streak(recs, level: str) -> int:
    """委托 escalation。"""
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
    """该层是否已判走完（**旧判据**：同层连续 2 次 NO_GAIN）。

    **只留给没有卡片上下文的调用方**（以及 `_level_done` 的降级路径）。
    有了卡片一律走 `_level_done` —— 路由用的是 `escalation.level_spent`
    （「候选池耗尽 / 还有候选从没跑过」也算没走完），两处判据必须同源，
    否则会复现实测矛盾：next 打印「跳过已走完的层：P1, P2」，而
    escalation 认为这两层没走完。
    """
    _e = _load("escalation")
    if _e is not None:
        return _e.level_exhausted(recs, level)
    return _level_nogain_streak(recs, level) >= LEVEL_NOGAIN_STREAK


def _level_done(card, recs, level: str, doc=None) -> bool:
    """该层是否**已经没得做**（card-aware，**新判据**）—— 委托 `level_spent`。

    为什么必须换判据：`_level_exhausted` 只看账本（连续 2 次 NO_GAIN），
    看不到候选池 —— 「该层还有 8 条候选从没跑过」时它会判走完，于是 nextstep
    跳过整层；而 `run` 的强制门用的是 `level_spent`，认为该层没走完。
    同一张卡两套结论 = 引擎自相矛盾（本次要收的第二个不一致）。

    `escalation.level_spent(recs, card_or_doc, level)` 的三条判据：
      · 连续 >=2 次 `REJECTED_NO_GAIN`（旧）
      · >=3 个变体且最好进展 <0.5%（旧）
      · **候选池全部终结 / 还有候选从没跑过**（新，需要卡片上下文）
    传 `doc`（已加载的 candidates 文档）可省一次读盘。
    """
    if not level:
        return False
    _e = _load("escalation")
    if _e is None:
        return _level_exhausted(recs, level)
    cand_doc = doc if isinstance(doc, dict) else card
    return bool(_e.level_spent(recs, cand_doc, level)[0])


def _route_snapshot(card) -> dict:
    """当前卡的瓶颈路由结论（`escalation.route_level` 的薄包装）。

    **失败不吞**：路由判据全来自卡片自己的机器字段（roofline / candidates /
    账本），读不出来说明卡坏了 —— 该报错就报错，不许静默退回旧语义
    （否则「next 讲 P0、run 拒 P0」的死锁会换了「无瓶颈信号」的壳复发）。
    """
    _e = _load("escalation")
    if _e is None:
        return {}
    return _e.route_level(card) or {}


def _route_detail(route) -> dict:
    """进 `plan.detail.route` 的**稳定快照**（只有对外承诺的五个字段）。

    为什么要进 detail：`loop.py next` 首屏只打印 `required_level` 一行，
    看不到「为什么是这层 / 跳过了哪些层 / 回退链是什么」，agent 只能按自己的
    直觉重排层级 —— 那正是 P0 换库被跳过的认知根因之一。
    """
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
    """瓶颈种类（`unknown` = 没有可核信号 → **必须完全退化旧行为**）。"""
    if not isinstance(route, dict):
        return "unknown"
    bn = route.get("bottleneck")
    if not isinstance(bn, dict):
        return "unknown"
    return str(bn.get("kind") or "unknown")


def _route_level(route) -> str:
    """路由要求的**最低可做层**（空串 = 没有路由结论，走旧语义）。"""
    if not isinstance(route, dict):
        return ""
    lv = str(route.get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def _below_route(cand, req: str) -> bool:
    """候选层**低于**路由层 `req` → `run` 的强制晋升门一定拒。

    `req` 为空（无瓶颈信号 / 路由给不出层）时恒 False —— 兼容旧语义。
    「没标层」的候选不算低于：`gate_problems` 对空层不做 P 轴拦截。
    """
    if not req or req not in LEVEL_ORDER:
        return False
    lv = _level_of(cand)
    return bool(lv) and LEVEL_ORDER.index(lv) < LEVEL_ORDER.index(req)


def _is_p0_swap_cand(cand) -> bool:
    """P0 换库候选（换实现栈）—— 不按层阶梯/层走完判据过滤。"""
    return (str((cand or {}).get("level") or "").upper() == "P0"
            and (str((cand or {}).get("direction") or "") == "swap-library"
                 or bool(str((cand or {}).get("library") or "").strip())))


def _hip_scaffold(card) -> dict:
    """这张卡**实际**有哪些 HIP 脚手架。缺失的键不返回（不编造路径）。

    为什么需要（2026-12-05）：`kernels/moe_ops.cpp` / `kernels/build.sh` /
    `impl-hip-native` 是**按 moe 卡写死**的。换到 op-flash-mla 时引擎照样
    让 agent 去填 `kernels/moe_ops.cpp`，而那个文件在卡里根本不存在
    （flash-mla 的手写实现是 `dev/sparse_mla_hip_glm.hip`）⇒ 指令不可执行。
    这里按实际文件推断，没有就不给。
    """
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
    """卡里是否已有**真 HIP 产物**（HIP 本体源或 impl-hip-native 有效记录）。

    注意：lightop 换库适配器**不算**（attempt-36 教训：那会变成绕开 HIP 的捷径）。
    """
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
    """挑候选的排序键：**低于路由层的排最后** → 该层是否走完 → 层级 → priority。

    · 默认（`req` 为空 = 没有瓶颈信号，或调用方没有卡片上下文）：
      **未走完的低层优先**，与旧行为逐位一致 —— 第 1 项恒 0、后三项就是原来的
      `(是否走完, 层级, priority)`。这是兼容性关键（测试与老调用方都按它写）。
    · 有路由（`req` 非空）：**低于 req 的候选排最后**（`run` 的强制门一定拒，
      引擎不能给一条自己会拒绝的指令）；等于/高于 req 的按原层级与 priority。

    `level_done` 传 card-aware 包装（plan_next 里是 `_route_done`）；不传则
    退回旧判据 `_level_exhausted`（无卡片的调用方/单测）。
    """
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
    """选了高层候选时，显式说明**跳过了哪些低层、为什么**（业主 B3 判据）。

    为什么必须写：不写的话 agent 看到 P2 候选只会照着做，
    永远不会知道「P0 换库根本没试」——那是本仓最贵的浪费（最便宜的一层被跳过）。

    理由只写**能从数据读出来的**，不编（按优先级取第一条）：
      · 有瓶颈路由：该层低于路由层 → **路由有意跳过**（run 会拒，附路由 reason 短摘要）
      · 该层已走完（新判据 `level_done` = `escalation.level_spent`）→ 走完了
      · 该层候选已实现（不在待实现池里）→ 会在跑实验时处理
      · 该层候选被前提拒（`premise_rejected`）→ 不可跑
    """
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
    """池子里还有没有**没被前提否决**的候选。

    为什么要这个判据：一条候选撞硬结论不该关停整张卡。
    实测 op-moe-layer-l1：28 条里 1 条 split-K 被证伪 → 原逻辑直接 stop，
    27 条候选（含 4 条 P0 换库）全被无视。
    """
    rid = {id(c) for c, _ in (rejected or [])}
    return any(id(c) not in rid for c in (pool or []))
