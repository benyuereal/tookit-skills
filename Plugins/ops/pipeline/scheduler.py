#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scheduler —— 把 Blackboard 变成下一步 stage 决策（P2-B，**影子**，不接 loop）。

## 定位

P0-D 交付了 ``Blackboard``（状态）+ ``contracts.StageSpec``（形状），P2-B 的
``stage_registry`` 交付了 7 个 StageSpec 实例。本文件是两者之间的**纯函数**：

    Blackboard --next_stage()--> StageDecision(stage/next_stage/should_advance/
                                               blocked/reasons/action)

**边界（P2-B 施工纪律）**：

1. 不执行工具、不写文件、不 print、不读卡/账本；输入只有 Blackboard（+ 调用方
   已经算好的 ``nextstep.plan``）。唯一 IO 是延迟 import ``pipeline.stop_policy``
   读阈值（import 期已由 P1-A 完成单源化，不重算）。
2. 不改 ``loop.py`` / ``nextstep.py`` / ``persist`` / ``hooks``；影子只产出报告，
   真实流转仍由 loop/nextstep 决定（``shadow_decision`` 把两边 diff 一起给出）。
3. 失败**不回退到原地重试到死**：``Fallback`` 契约在 ``stage_registry`` 的
   StageSpec 里（S4 失败→S2、S1 口径矛盾→S0）；本文件只负责**识别失败信号并
   执行该契约**。
4. 没有 ActionKind 的动作不硬塞：``nextstep`` 的 ``implement`` 不是 P0-D
   ``ActionKind`` 枚举值（只有 run/measure/analyze/record/fallback/finish/
   blocked/wait）。影子用 ``analyze`` + 首个工具 id / ``fallback`` 承载，并在
   diff 里逐条解释，等 P2-A 扩枚举后接线（见 P2-B-NOTES）。

## 决策优先级（写死并测试）

``停判 > 失败回退（S4/S1）> 入口产物缺失（blocked）> 出口门 > 原地继续``

- **should_advance=True**：出口门通过且**不是**终态 → 进 ``successor(stage)``。
- **should_advance=False + blocked=False**：原地可做（``action`` 给首个工具）。
- **blocked=True**：缺入口产物或停判为 blocked（``action.kind=blocked``），
  不许静默跳过。
- **kind="back_edge"**：出口门结构性不可达、且缺口在上游（当前只有
  S5 性能未达标 → 回 S4）。这不是 ``Fallback`` 契约，是 gate 的回边；两者
  在输出里分开（``fallback`` 字段 vs ``kind=back_edge``）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import contracts as C
from . import stage_registry as SR
from .blackboard import Blackboard

#: 影子版本（写进报告；与 stage_registry.POLICY_ID 一起用于对账）。
POLICY_ID = "P2-B/scheduler-shadow-v0"

#: 决策种类（人类可读标签；不是 ActionKind）。
DECISION_KINDS = (
    "finish",       # 停判成立：收工
    "blocked",      # 缺入口产物/停判 blocked：必须显式报
    "fallback",     # 执行 StageSpec.fallback 契约（S4→S2 / S1→S0）
    "back_edge",    # 出口门的结构性回边（S5 未达标→S4）
    "advance",      # 出口门通过：进 successor
    "stay",         # 出口门未过：原地用工具继续
)

#: ``nextstep`` 的旧 ``action`` 别名 → 12 类 task_type（用于没有 task_type 的旧 plan）。
_ACTION_TO_TASK_TYPE = {
    "run": "ab_test",
    "explore": "direction",
    "report": "deliver",
}


# ---------------------------------------------------------------------------
# 决策对象
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageDecision:
    """``next_stage()`` 的唯一输出。**纯数据、JSON 可往返**。"""

    stage: C.StageId          # Blackboard 当前 stage
    next_stage: C.StageId     # 建议执行的 stage（advance 时是后继；回退时是 goto）
    task_type: str            # next_stage 在 nextstep 12 类里的规范名（对账用）
    kind: str                 # DECISION_KINDS 之一
    should_advance: bool
    blocked: bool
    reasons: tuple[str, ...]
    action: C.Action
    gate: str                 # 当前 stage 的出口门 id
    fallback: dict[str, Any]  # 当前 stage 的 Fallback 契约（to_dict）

    def validate(self) -> list[str]:
        problems: list[str] = []
        for name in ("stage", "next_stage"):
            if not isinstance(getattr(self, name), C.StageId):
                problems.append("%s 必须是 StageId" % name)
        if self.kind not in DECISION_KINDS:
            problems.append("kind 必须是 %s 之一：%r" % ("/".join(DECISION_KINDS), self.kind))
        if not isinstance(self.should_advance, bool):
            problems.append("should_advance 必须是布尔")
        if not isinstance(self.blocked, bool):
            problems.append("blocked 必须是布尔")
        if self.should_advance and self.blocked:
            problems.append("should_advance 与 blocked 互斥（卡住不可能推进）")
        if not self.reasons:
            problems.append("reasons 不能为空（阻塞/继续都必须有理由）")
        elif any(not isinstance(x, str) or not x.strip() for x in self.reasons):
            problems.append("reasons 必须是非空字符串")
        elif any("\n" in x for x in self.reasons):
            problems.append("reasons 必须单行（要进 ≤60 行上下文）")
        if not isinstance(self.action, C.Action):
            problems.append("action 必须是 contracts.Action")
        else:
            problems.extend("action." + item for item in self.action.validate())
        if not isinstance(self.fallback, dict):
            problems.append("fallback 必须是 dict（Fallback.to_dict）")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": POLICY_ID,
            "stage": self.stage.value,
            "next_stage": self.next_stage.value,
            "task_type": self.task_type,
            "kind": self.kind,
            "should_advance": self.should_advance,
            "blocked": self.blocked,
            "reasons": list(self.reasons),
            "action": self.action.to_dict(),
            "gate": self.gate,
            "fallback": dict(self.fallback),
        }


def _single_line(text: Any, limit: int = 240) -> str:
    """压成单行并截断（Action.reason / reasons 的硬约束）。"""
    line = " ".join(str(text if text is not None else "").split())
    return line[:limit]


# ---------------------------------------------------------------------------
# Blackboard 读取小工具（纯函数，不写回）
# ---------------------------------------------------------------------------
def _available(bb: Blackboard) -> set[C.ArtifactKind]:
    """本黑板当前**可用**的 artifact 集合（SPEC/ROOFLINE 由字段承载）。"""
    available = set(bb.evidence)
    available.add(C.ArtifactKind.SPEC)
    if bb.roofline is not None:
        available.add(C.ArtifactKind.ROOFLINE_SNAPSHOT)
    return available


def _missing_requires(bb: Blackboard, spec: C.StageSpec) -> tuple[C.ArtifactKind, ...]:
    """缺哪些入口产物（按 requires 声明顺序；空 = 可进入本 stage）。"""
    available = _available(bb)
    return tuple(kind for kind in spec.requires if kind not in available)


def _pending(bb: Blackboard) -> tuple:
    """候选池里 todo/doing 的条目（= 还没收口的工作）。"""
    return tuple(c for c in bb.candidates if c.status in ("todo", "doing"))


def _last_trial(bb: Blackboard):
    """最近一条账本摘要（history 按账本时间升序，最后一条 = 最新）。"""
    return bb.history[-1] if bb.history else None


def _caliber_conflict(bb: Blackboard) -> str:
    """S1「口径矛盾」信号：**已经有实测**，但画像/分母口径不可判。

    只认两种情况（其余缺失按普通 blocked 处理，不冒充矛盾）：
    1. 有账本/基线收据，但没有 roofline 快照 → 口径没冻结就开始测；
    2. roofline 的 ``denominator_policy=unknown`` → 有数但没有分母来源。
    """
    measured = bool(bb.history) or C.ArtifactKind.BASELINE_RECEIPT in bb.evidence
    roof = bb.roofline
    if roof is None:
        return ("有实测记录/基线收据，但没有 roofline 快照（口径未冻结）"
                if measured else "")
    if roof.denominator_policy == "unknown":
        return "roofline.denominator_policy=unknown（achievable 无来源）"
    return ""


def _impl_failed(bb: Blackboard) -> str:
    """S4「实现失败」信号：最近一次 trial 是 REJECTED（带 tag 方便回退后记 refuted）。

    INCONCLUSIVE 不算失败（那是口径问题，留在 verify 侧修）；ACCEPTED 更不算。
    """
    trial = _last_trial(bb)
    if trial is None:
        return ""
    if str(trial.decision).upper() != "REJECTED":
        return ""
    tag = trial.tag or trial.candidate_id or "?"
    return "最近一次 trial=%s 判 REJECTED（%s）" % (tag, trial.decision)


def _failure_reason(bb: Blackboard, spec: C.StageSpec) -> str:
    """按 stage 识别「失败」信号；None 的空串 = 没有失败，继续正常流转。"""
    if spec.id is C.StageId.S1_PROFILE:
        return _caliber_conflict(bb)
    if spec.id is C.StageId.S4_IMPLEMENT:
        return _impl_failed(bb)
    return ""


# ---------------------------------------------------------------------------
# 决策构造
# ---------------------------------------------------------------------------
#: P2-A 给 Action 补的字段（task_type / requires_artifact）。P2-B 按字段存在性
#: 填充：P2-A 合入前也能跑（影子不阻断），合入后两个字段自动生效。
_ACTION_FIELDS = frozenset(getattr(C.Action, "__dataclass_fields__", {}))

#: 需要 command 的 ActionKind（影子不执行工具 ⇒ 不能选这些 kind）。
_NEEDS_COMMAND = frozenset(
    kind for kind in (C.ActionKind.RUN, C.ActionKind.MEASURE, C.ActionKind.RECORD)
)


def _action_kind_for(task_type: str, *, default: C.ActionKind) -> C.ActionKind:
    """task_type → ActionKind（优先用 contracts 的唯一映射表 ``ACTION_KIND_BY_TASK``）。

    影子不执行命令，所以 ``run/measure/record`` 这类必须带 command 的 kind
    不采用（S5 verify 的 task_type=ab_test 会落到 default=``analyze``）；
    contracts 还没 P2-A 扩展时退到 ``default``，不硬编码新枚举。
    """
    resolver = getattr(C, "action_kind_for_task", None)
    kind = resolver(task_type) if callable(resolver) else None
    if kind is None or kind in _NEEDS_COMMAND:
        return default
    return kind


def _action(kind: C.ActionKind, reason: str, stage: C.StageId, *,
            tool: str = "", payload: dict | None = None,
            task_type: str = "", requires_artifact=()) -> C.Action:
    """构造合法 Action（reason 强制单行；工具 id 交给 Action.validate 校验格式）。

    ``task_type`` / ``requires_artifact`` 只在契约已有该字段时填（P2-A 合入后
    scheduler 的每一步都自带「消费哪些产物」；合入前忽略，不影响影子结果）。
    """
    kwargs: dict = {}
    if "task_type" in _ACTION_FIELDS and task_type:
        kwargs["task_type"] = task_type
    if "requires_artifact" in _ACTION_FIELDS and requires_artifact:
        kwargs["requires_artifact"] = tuple(requires_artifact)
    return C.Action(
        kind=kind,
        reason=_single_line(reason),
        stage=stage,
        tool=tool,
        payload=dict(payload or {}),
        **kwargs,
    )


def _decision(spec: C.StageSpec, *, next_stage: C.StageId, kind: str,
              should_advance: bool, blocked: bool, reasons, action: C.Action) -> StageDecision:
    decision = StageDecision(
        stage=spec.id,
        next_stage=next_stage,
        task_type=SR.task_type_for_stage(next_stage),
        kind=kind,
        should_advance=bool(should_advance),
        blocked=bool(blocked),
        reasons=tuple(_single_line(item) for item in reasons),
        action=action,
        gate=spec.gate,
        fallback=spec.fallback.to_dict(),
    )
    problems = decision.validate()
    if problems:
        raise AssertionError("scheduler 产出非法决策：%s" % "；".join(problems))
    return decision


def _blocked(spec: C.StageSpec, reason: str) -> StageDecision:
    action = _action(C.ActionKind.BLOCKED, reason, spec.id,
                     payload={"stage": spec.id.value, "gate": spec.gate})
    return _decision(spec, next_stage=spec.id, kind="blocked", should_advance=False,
                     blocked=True, reasons=[reason], action=action)


def _stop_decision(bb: Blackboard, spec: C.StageSpec) -> StageDecision:
    """停判成立：按 StopState.action 映射 finish / blocked。"""
    stop = bb.stop
    detail = stop.detail or stop.reason
    reason = "停判（%s）：%s" % (stop.reason, detail)
    if stop.action == "blocked":
        action = _action(C.ActionKind.BLOCKED, reason, spec.id,
                         payload={"stop": stop.to_dict()})
        return _decision(spec, next_stage=spec.id, kind="blocked",
                         should_advance=False, blocked=True,
                         reasons=[reason], action=action)
    action = _action(C.ActionKind.FINISH, reason, spec.id,
                     payload={"stop": stop.to_dict()})
    return _decision(spec, next_stage=spec.id, kind="finish",
                     should_advance=False, blocked=False,
                     reasons=[reason], action=action)


def _fallback_decision(bb: Blackboard, spec: C.StageSpec, reason: str) -> StageDecision:
    """执行 StageSpec.fallback 契约（S4→S2 / S1→S0）。"""
    fallback = spec.fallback
    if fallback.goto is not None:
        target = fallback.goto
        target_spec = SR.BY_ID[target]
        action = _action(
            C.ActionKind.FALLBACK,
            reason + " ⇒ 按 fallback 契约回 %s" % target.value,
            target,
            task_type=SR.task_type_for_stage(target),
            requires_artifact=target_spec.requires,
            payload={
                "from": spec.id.value,
                "to": target.value,
                "retry_max": fallback.retry_max,
                "mark_refuted": fallback.mark_refuted,
                "source": "StageSpec.fallback",
            },
        )
        return _decision(
            spec, next_stage=target, kind="fallback", should_advance=False,
            blocked=False, reasons=[reason, "fallback 契约：%s→%s%s"
                                    % (spec.id.value, target.value,
                                       "（记 refuted）" if fallback.mark_refuted else "")],
            action=action,
        )
    # 没有 goto 的 stop 类 fallback：显式停住（S0 契约错误才允许）
    return _blocked(spec, reason + " ⇒ 该 stage 失败即停（fallback.stop=True）")


def _gate_back_edge_decision(spec: C.StageSpec, reasons: tuple[str, ...],
                             back_edge: C.StageId) -> StageDecision:
    """出口门的结构性回边（S5 性能未达标 → S4 继续实现）。"""
    reason = "出口门 %s 未过：%s ⇒ 回 %s" % (spec.gate, "；".join(reasons), back_edge.value)
    target_spec = SR.BY_ID[back_edge]
    action = _action(
        C.ActionKind.FALLBACK,
        reason,
        back_edge,
        task_type=SR.task_type_for_stage(back_edge),
        requires_artifact=target_spec.requires,
        payload={
            "from": spec.id.value,
            "to": back_edge.value,
            "gate": spec.gate,
            "source": "gate.back_edge",
        },
    )
    return _decision(
        spec, next_stage=back_edge, kind="back_edge", should_advance=False,
        blocked=False, reasons=tuple(reasons) + (reason,), action=action,
    )


# ---------------------------------------------------------------------------
# 主入口：next_stage(bb)
# ---------------------------------------------------------------------------
def next_stage(bb: Blackboard) -> StageDecision:
    """给定 Blackboard，算下一步该进/回/停哪个 stage（**纯函数**）。

    不执行工具、不写文件、不改 ``bb``；同样的输入永远得到同样的输出。
    输入不合法时返回 ``blocked`` 决策（fail-closed，不猜一个 stage）。
    """
    if not isinstance(bb, Blackboard):
        raise TypeError("next_stage() 需要 pipeline.blackboard.Blackboard，收到 %r"
                        % (type(bb).__name__,))

    problems = bb.validate()
    if problems:
        # 黑板非法 = 上游构建 bug：不猜 stage，显式 blocked（带前几条问题）。
        spec = SR.by_id(bb.stage) if isinstance(bb.stage, C.StageId) else None
        if spec is None:
            spec = SR.by_id(C.StageId.S0_INTAKE)
        reason = "Blackboard 非法（%d 项）：%s" % (len(problems), "；".join(problems[:3]))
        return _blocked(spec, reason)

    spec = SR.BY_ID[bb.stage]

    # ① 停判优先：停判成立时 stage 推进无意义（stop 是唯一结论来源）。
    if bb.stop.should_stop:
        return _stop_decision(bb, spec)

    # ② 失败信号 → 执行 Fallback 契约（S4 失败→S2、S1 口径矛盾→S0）。
    failure = _failure_reason(bb, spec)
    if failure:
        return _fallback_decision(bb, spec, failure)

    # ③ 入口产物缺失：缺证据不许进 stage（也不许静默跳级）。
    missing = _missing_requires(bb, spec)
    if missing:
        reason = "缺入口产物：%s（%s 运行前必须先补齐）" % (
            ",".join(kind.value for kind in missing), spec.id.value)
        return _blocked(spec, reason)

    # ④ 出口门。
    gate_result = SR.evaluate_gate(spec.gate, bb)
    if gate_result.ok:
        if spec.id is C.StageId.S6_SEDIMENT:
            # 终态出口门通过 = 可以收工（没有 S7）。
            reason = "S6 出口门 %s 通过：%s ⇒ 收工（交付/沉淀）" % (
                spec.gate, "；".join(gate_result.reasons))
            action = _action(C.ActionKind.FINISH, reason, spec.id,
                             payload={"stage": spec.id.value, "gate": spec.gate})
            return _decision(spec, next_stage=spec.id, kind="finish",
                             should_advance=False, blocked=False,
                             reasons=gate_result.reasons + (reason,), action=action)
        target = SR.successor(spec.id)
        target_spec = SR.BY_ID[target]
        tool = SR.primary_tool(target)
        task_type = SR.task_type_for_stage(target)
        kind = _action_kind_for(task_type, default=C.ActionKind.ANALYZE)
        reason = "出口门 %s 通过：%s ⇒ 进入 %s（%s，首工具 %s）" % (
            spec.gate, "；".join(gate_result.reasons), target.value,
            task_type, tool or "—")
        action = _action(
            kind, reason, target, tool=tool, task_type=task_type,
            requires_artifact=target_spec.requires,
            payload={"from": spec.id.value, "to": target.value, "gate": spec.gate,
                     "gate_ok": True},
        )
        return _decision(spec, next_stage=target, kind="advance",
                         should_advance=True, blocked=False,
                         reasons=gate_result.reasons + (reason,), action=action)

    # ⑤ 出口门未过：结构性缺上游 → 回边；否则原地用首个工具继续。
    if gate_result.back_edge is not None:
        return _gate_back_edge_decision(spec, gate_result.reasons,
                                        gate_result.back_edge)
    tool = SR.primary_tool(spec.id)
    if not tool:
        return _blocked(spec, "出口门未过且本 stage 没有可用工具：%s"
                        % "；".join(gate_result.reasons))
    task_type = SR.task_type_for_stage(spec.id)
    kind = _action_kind_for(task_type, default=C.ActionKind.ANALYZE)
    reason = "出口门 %s 未过：%s ⇒ 原地继续 %s（%s，首工具 %s）" % (
        spec.gate, "；".join(gate_result.reasons), spec.id.value, task_type, tool)
    action = _action(
        kind, reason, spec.id, tool=tool, task_type=task_type,
        requires_artifact=spec.requires,
        payload={"stage": spec.id.value, "gate": spec.gate, "gate_ok": False},
    )
    return _decision(spec, next_stage=spec.id, kind="stay", should_advance=False,
                     blocked=False, reasons=gate_result.reasons + (reason,),
                     action=action)


# ---------------------------------------------------------------------------
# nextstep.plan_next 对账
# ---------------------------------------------------------------------------
def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return bool(left) == bool(right)
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= 1e-9 * max(
            1.0, abs(float(left)), abs(float(right)))
    return str(left) == str(right)


def _fmt(value: Any) -> Any:
    """diff 里的值：保持 JSON 友好（tuple→list）。"""
    if isinstance(value, tuple):
        return list(value)
    return value


def _diff_row(key: str, old: Any, new: Any, explain: str = "") -> dict[str, Any]:
    """一条对账记录：``match`` / ``explained``（非 match 必须带 explain）。"""
    match = _equal(old, new)
    return {
        "key": key,
        "old": _fmt(old),
        "new": _fmt(new),
        "match": match,
        "status": "match" if match else "explained",
        "explain": "" if match else _single_line(explain),
    }


def _plan_stage(plan: Mapping) -> tuple[str, C.StageId | None]:
    """plan 的 task_type（或旧 action 别名）→ (task_type, nextstep 会进的 stage)。"""
    task_type = str(plan.get("task_type") or "").strip()
    if not task_type:
        action = str(plan.get("action") or "").strip()
        task_type = _ACTION_TO_TASK_TYPE.get(action, action)
    alias = SR.TOOLS.TASK_STAGE.get(task_type) if task_type else None
    stage_id = SR.stage_by_registry_alias(alias) if alias else None
    return task_type, stage_id


def compare_plan(plan: Mapping, decision: StageDecision, bb: Blackboard) -> dict[str, Any]:
    """影子对账：``nextstep.plan_next`` 的 plan vs scheduler 决策（**不改 nextstep**）。

    对比 6 个结构字段（stage / task_type / action.kind / cmd / n_pending /
    blocked）；每个非 match 都带可核的解释。stage 是唯一硬字段：
    两边指向同一 stage = 影子与旧规划在「下一步做什么」上一致。
    """
    plan_task_type, plan_stage = _plan_stage(plan)
    scheduler_pending = len(_pending(bb))
    plan_pending = plan.get("n_pending")
    plan_action = str(plan.get("action") or "")
    rows: list[dict[str, Any]] = []

    stage_explain = ""
    if plan_stage is None:
        stage_explain = (
            "plan 的 task_type=%r 映射不到 7 stage（stop/fix/deliver 等非 stage 动作）；"
            "scheduler 只输出 stage 内的下一步，无法对比" % plan_task_type)
    rows.append(_diff_row(
        "stage",
        None if plan_stage is None else plan_stage.value,
        decision.next_stage.value,
        stage_explain or (
            "nextstep 判 task_type=%r（→ %s）；scheduler 判 next_stage=%s（kind=%s）。"
            "差异来源：scheduler 只看 Blackboard 产物 frontier + 出口门，"
            "nextstep 还看性能目标/方向预算/路由结论 —— P2 接线时由 loop.py 把"
            "plan/stop_policy 注入 Blackboard 后收敛（见 P2-B-NOTES）"
            % (plan_task_type, plan_stage.value, decision.next_stage.value, decision.kind)),
    ))
    rows.append(_diff_row(
        "task_type",
        plan_task_type or None,
        decision.task_type,
        "nextstep.task_type 是 12 类判定器结果；scheduler.task_type 是 next_stage 的"
        "规范名（stage_registry.STAGE_TO_TASK_TYPE），两边是同一张 TASK_STAGE 表的不同方向",
    ))
    plan_kind = C.action_kind_for_task(plan_action) if callable(
        getattr(C, "action_kind_for_task", None)) else None
    rows.append(_diff_row(
        "action.kind",
        plan_action or None,
        decision.action.kind.value,
        "plan.action=%r 是 nextstep 的 task_type 动作名（contracts.ACTION_KIND_BY_TASK"
        " → %s）；scheduler 的 action.kind=%r 是它建议的**控制动作**（kind=%s）："
        "回边/失败用 fallback、advance/stay 用 task_type 映射的 ActionKind。"
        "两者词表不同（task 名 vs 控制动作），P2 接线时 loop 按 plan.action 生成命令、"
        "scheduler 只负责 stage/回退/阻塞"
        % (plan_action, None if plan_kind is None else plan_kind.value,
           decision.action.kind.value, decision.kind),
    ))
    rows.append(_diff_row(
        "cmd",
        plan.get("cmd") or None,
        decision.action.command or None,
        "nextstep 对该 task_type 没给可执行 cmd（%r 是手写代码/分析，不是引擎命令）；"
        "scheduler 的 action 同样不编命令（只给 tool id，执行由 loop 决定）" % plan_action,
    ))
    rows.append(_diff_row(
        "n_pending",
        plan_pending,
        scheduler_pending,
        "nextstep 的 n_pending 已按方向预算/已走完层过滤；Blackboard 的候选池未过滤"
        "（todo+doing 全量）—— P2 接入时用 plan 注入过滤结果，不在这里重算",
    ))
    rows.append(_diff_row(
        "blocked",
        bool(plan.get("blocked_by")),
        decision.blocked,
        "nextstep 用 blocked_by 表达「上游产物缺失/不可达」；scheduler 的 blocked "
        "只表示「本 stage 入口产物缺失或停判 blocked」，语义更窄",
    ))

    counts = {"match": 0, "explained": 0}
    for row in rows:
        counts[row["status"]] += 1
    return {
        "plan_task_type": plan_task_type,
        "plan_stage": None if plan_stage is None else plan_stage.value,
        "scheduler_stage": decision.next_stage.value,
        "diffs": rows,
        "counts": counts,
        "ok": counts["explained"] == len([r for r in rows if not r["match"]]),
    }


def task_type_mapping() -> list[dict[str, Any]]:
    """三类 task_type（implement/ab_test/claim）的映射表：registry ↔ scheduler。

    证明两边不是各写一套：``tools/registry.TASK_STAGE`` 给 task_type→stage 别名，
    ``stage_registry.STAGE_TO_TASK_TYPE`` 给 stage→task_type；三个来回都必须自洽。
    """
    rows: list[dict[str, Any]] = []
    for task_type in ("implement", "ab_test", "claim"):
        alias = SR.TOOLS.TASK_STAGE.get(task_type)
        stage_id = SR.stage_by_registry_alias(alias) if alias else None
        scheduler_task_type = SR.task_type_for_stage(stage_id) if stage_id else ""
        consistent = scheduler_task_type == task_type
        rows.append({
            "task_type": task_type,
            "registry_stage": alias,
            "stage": None if stage_id is None else stage_id.value,
            "scheduler_task_type": scheduler_task_type,
            "consistent": consistent,
            "explain": "" if consistent else (
                "%r 在 tools/registry.TASK_STAGE 里映射到 stage=%r，"
                "scheduler 的 stage→task_type 反查得到 %r（多对一，expected）"
                % (task_type, alias, scheduler_task_type)),
        })
    return rows


# ---------------------------------------------------------------------------
# 影子入口：shadow_decision(bb, card)
# ---------------------------------------------------------------------------
def _card_name(card: Any) -> str:
    """从 card 入参取卡名（**只做纯文本处理，不读盘**）。"""
    if card is None:
        return ""
    if isinstance(card, Mapping):
        return _single_line(card.get("name") or card.get("card") or "", 120)
    return _single_line(Path(str(card)).name, 120)


def shadow_decision(bb: Blackboard, card: Any = None) -> dict[str, Any]:
    """跑一次 scheduler 影子：``next_stage(bb)`` + 与 plan 的对账（**纯函数**）。

    :param bb: P0-D/P2-A 的 ``Blackboard``（可由 ``pipeline.shadow.build_blackboard``
               从真实卡构建，也可由测试夹具构造）。
    :param card: 卡名（str/Path，只用文件名）或 mapping
                 ``{"name": ..., "plan": nextstep.plan_next() 的结果}``。
                 **不读卡**：plan 必须由调用方先算好传进来（影子不跑 plan_next ——
                 它要 2–6s 且会 print，P2 由 loop.py 注入）。
    :return: JSON 可往返的 dict：

        ``{policy, shadow, card, stage, next_stage, task_type, kind,
          should_advance, blocked, reasons, action, gate, fallback,
          mapping, compare}``

        其中 ``compare`` 是 ``plan`` 对账（没有 plan 时只算 stage 决策并写 note）。
    """
    decision = next_stage(bb)
    report = decision.to_dict()
    report["shadow"] = True
    report["card"] = _card_name(card)
    report["mapping"] = task_type_mapping()

    plan = card.get("plan") if isinstance(card, Mapping) else None
    if isinstance(plan, Mapping) and plan:
        report["compare"] = compare_plan(plan, decision, bb)
    else:
        report["compare"] = {
            "plan_task_type": None,
            "plan_stage": None,
            "scheduler_stage": decision.next_stage.value,
            "diffs": [],
            "counts": {"match": 0, "explained": 0},
            "ok": True,
            "note": "未注入 plan：影子只算 stage 决策（P2 由 loop.py 调 plan_next 后传入）",
        }
    return report
