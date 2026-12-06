# -*- coding: utf-8 -*-
"""
调度器：`_PLAN_STEPS` 顺序短路（原守卫链顺序 = 行为契约）。
"""
from __future__ import annotations

from pathlib import Path

from plan.blocked import (attach as _attach_blocked)
from plan.common import (MAX_LISTED, _load)
from plan.context import (_PlanCtx,
    _prepare_budget,
    _prepare_candidates,
    _prepare_champion,
    _prepare_closing)
from plan.plans import (plan_ab_test,
    plan_fix,
    plan_implement)
from plan.plans import (plan_ablate,
    plan_claim,
    plan_deliver,
    plan_isa,
    plan_paired,
    plan_promote,
    plan_sediment)
from plan.plans import (plan_analyze,
    plan_card,
    plan_direction,
    plan_stop)




# ══════════════════════════════════════════════════════════════════════════
# 调度器：顺序 = 原 `_plan_next_impl` 守卫链的顺序（行为契约）。
# 每项 `(判定函数, phase)`；phase=None 表示「只计算、不判定」的预处理阶段。
# ══════════════════════════════════════════════════════════════════════════

_PLAN_STEPS = (
    (plan_stop, "floor"),                 # ⓪ 地板：贴地板收工
    (plan_card, "main"),                  # ① card
    (plan_analyze, "main"),               # ② analyze
    (_prepare_candidates, None),          # 原 L3406-3436：已封方向/硬前提/已完成变体
    (_prepare_budget, None),              # 原 L3440-3487：预算字段
    (plan_deliver, "budget"),             # 收尾链 A：预算告急 → 先交付
    (plan_sediment, "budget"),            # 收尾链 A：预算告急 → 沉淀
    (plan_stop, "budget"),                # 收尾链 A：预算告急 → 收工
    (plan_direction, "main"),             # ③b direction
    (plan_fix, "premise"),                # ③c-1 premise：可修 → fix
    (plan_stop, "premise"),               # ③c-1 premise：撞硬结论 → stop
    (plan_fix, "preflight"),              # ③c preflight → fix
    (plan_deliver, "ceiling"),            # ③c-2 物理触顶 → 交付
    (plan_sediment, "ceiling"),           # ③c-2 物理触顶 → 沉淀
    (plan_stop, "ceiling"),               # ③c-2 物理触顶 → 收工
    (plan_implement, "escalation"),       # ③d 强制晋升（换语言）
    (plan_implement, "hip"),              # ⑤' 强制 HIP
    (plan_implement, "main"),             # ④ implement
    (plan_ab_test, "main"),               # ⑤ ab_test
    (plan_implement, "route"),            # ④' 路由层断粮
    (_prepare_champion, None),            # ⑥-⑫ 冠军链头部变量
    (plan_deliver, "champion_e2e"),       # ⑤'' PENDING_E2E → 交付命令转正
    (plan_fix, "champion_e2e"),           # ⑤'' 未声明 e2e → fix
    (plan_implement, "champion_runnable"),  # ⑥ 冠军不可运行 → implement
    (plan_implement, "champion_ablate"),  # ⑥ ablate all_missing → 先造消融件
    (plan_ablate, "champion"),            # ⑥ ablate
    (plan_isa, "champion"),               # ⑥ isa
    (plan_paired, "champion"),            # ⑦ paired
    (plan_claim, "champion"),             # ⑧ claim
    (plan_promote, "champion"),           # ⑨ promote
    (plan_deliver, "champion"),           # ⑩ deliver
    (plan_sediment, "champion"),          # ⑪ sediment
    (plan_analyze, "chain_done"),         # ⑫ 链齐：分析过期 → analyze
    (plan_implement, "chain_done"),       # ⑫ 链齐：性能目标未达标 → implement
    (plan_stop, "chain_done"),            # ⑫ 链齐 → stop
    (plan_paired, "noise"),               # 无冠军分支：噪声 → paired
    (plan_claim, "noise"),                # 无冠军分支：claim
    (plan_stop, "premise_second"),        # 第二个合法 stop 理由
    (_prepare_closing, None),             # 收尾三分支字段
    (plan_deliver, "closing"),            # 收尾：补交付
    (plan_sediment, "closing"),           # 收尾：沉淀
    (plan_implement, "closing"),          # 收尾：性能目标未达标
    (plan_stop, "closing"),               # 收尾：stop
    (plan_direction, "fallback"),         # ⑫ 回到方向
)
def _plan_next_impl(card_dir, limit: int = MAX_LISTED, *, gates=None,
                    hooks=None) -> dict:
    ctx = _PlanCtx(card_dir, limit, hooks=hooks)
    # TRACE-1：signature 埋点**只有一个位置**（判定的唯一输入就在这里组装完
    # 一侧）—— 逐个判定器加会散成 12 份，且漏掉新增判定器。trace 关闭时
    # `_trace_plan` 早退，零成本。
    _trace_ctx = _trace_plan_ctx(card_dir, ctx)
    for _fn, _phase in _PLAN_STEPS:
        if gates is not None:
            _gate = gates.get((_fn, _phase))
            if _gate is not None and not _gate(ctx):
                continue
        _plan = _fn(ctx) if _phase is None else _fn(ctx, _phase)
        if _plan is not None:
            # P4-C：所有出口统一挂 `blocked`（五字段可解释阻塞）。
            # 放在**唯一出口**而不是各判定器里 —— 漏一个判定器就少一类阻塞，
            # 而真臂只会看到「引擎什么都没说」。
            # FIX16：语言门的 `how_to_satisfy` 要按**卡状态**给可执行出路
            # （三段/诊断/重开），所以把卡路径显式传下去 —— plan["card"] 是
            # 卡**名**（cid），不是路径。
            _plan = _attach_blocked(_plan, card=card_dir)
            # TRACE-1：decision 埋点同样只在**唯一出口** —— 谁判的（哪个
            # 判定器+阶段）、判成什么、为什么、阻塞在哪，一条事件全带上。
            _trace_plan(card_dir, _trace_ctx, _fn, _phase, _plan)
            return _plan
    raise AssertionError("_plan_next_impl: 守卫链没有出口（不应到达）")  # pragma: no cover


#: TRACE-1 埋点：plan 判定入口/出口（纯旁路，异常全部吞掉）。
def _trace_mod():
    """延迟加载 engine/trace.py（plan/ 包按路径加载兄弟模块）。"""
    try:
        return _load("trace")
    except Exception:                                # noqa: BLE001
        return None


def _trace_plan_ctx(card_dir, ctx):
    """组装 signature 事件的载荷；trace 关闭时返回 None（不做任何计算）。"""
    try:
        mod = _trace_mod()
        if mod is None or not mod.writer().enabled:
            return None
        _pending = [str(c.get("id")) for c in (getattr(ctx, "pending", None) or [])
                    if isinstance(c, dict) and c.get("id")][:20]
        _proposed = [str(c.get("id")) for c in (getattr(ctx, "proposed", None) or [])
                     if isinstance(c, dict) and c.get("id")][:20]
        _refuted = [str(r.get("id")) for r in (getattr(ctx, "refuted", None) or [])
                    if isinstance(r, dict) and r.get("id")][:20]
        mod.event(
            "signature",
            card=str(getattr(ctx, "cid", "") or Path(card_dir).name),
            state={
                "n_records": len(getattr(ctx, "recs", None) or []),
                "n_claimable": len(getattr(ctx, "calib", None) or []),
                "n_pending": len(_pending),
                "n_proposed": len(_proposed),
                "n_refuted": len(_refuted),
                "pending": _pending,
                "proposed": _proposed,
                "refuted": _refuted,
                "route_kind": str(getattr(ctx, "route_kind", "") or ""),
                "route_level": str(getattr(ctx, "route_req", "") or ""),
                "route_active": bool(getattr(ctx, "route_active", False)),
                "champion": str((getattr(ctx, "champ", None) or {}).get("tag") or ""),
                "first_champion": bool(getattr(ctx, "first_champ", False)),
                "budget_low": bool(getattr(ctx, "budget_low", False)),
                "budget_critical": bool(getattr(ctx, "budget_critical", False)),
                "left_s": getattr(ctx, "left_s", None),
            },
            n_steps=len(_PLAN_STEPS))
        return mod.writer().trace_id
    except Exception:                                # noqa: BLE001
        return None


def _trace_plan(card_dir, trace_id, fn, phase, plan):
    """decision 埋点：判定器 + 阶段 + 结果（task_type/cmd/blocked/why）。"""
    try:
        mod = _trace_mod()
        if mod is None or trace_id is None:
            return
        _w = mod.writer()
        # 同进程内 trace_id 以 writer 为准：`next` 先建 writer 再判定，signature
        # 事件里记的就是它的 trace_id；跨命令调用（另一个进程）则各自一条。
        if getattr(_w, "trace_id", None):
            trace_id = _w.trace_id
        _detail = plan.get("detail") if isinstance(plan, dict) else {}
        _blocked = plan.get("blocked") if isinstance(plan, dict) else None
        _first_blocked = None
        if isinstance(_blocked, list) and _blocked:
            _b0 = _blocked[0]
            _first_blocked = (_b0.get("rule_id") if isinstance(_b0, dict)
                              else str(_b0))
        mod.event(
            "decision",
            trace_id=trace_id,
            decision=str(plan.get("task_type") or plan.get("action") or ""),
            action=str(plan.get("action") or ""),
            why=str(plan.get("why") or plan.get("reason") or ""),
            cmd=str(plan.get("cmd") or ""),
            rule_id=_first_blocked,
            planner=getattr(fn, "__name__", str(fn)),
            phase=phase or "",
            blocked_by=[str(x) for x in (plan.get("blocked_by") or [])][:20],
            upstream=[str(x) for x in (plan.get("upstream") or [])][:20],
            n_required_actions=len(
                ((_detail or {}).get("required_actions") or [])
                if isinstance(_detail, dict) else []),
            card=str(Path(card_dir).name))
    except Exception:                                # noqa: BLE001
        pass

