#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from . import command as CMD
from . import producers as PROD
from . import rules
from .blackboard import Blackboard
from .contracts import (
    Action,
    ActionKind,
    ArtifactKind,
    ContractError,
    GateProblem,  # FIX4 P0-2 + FIX1：唯一 blocked dataclass（五字段；Action.blocked 元素）
    action_kind_for_task,
    is_exempt_purpose,
)

__all__ = [
    "CANONICAL_TASKS",
    "TASK_PHASES",
    "PENDING_CANDIDATE_STATUSES",
    "SIGNATURE_FIELDS",
    "INCONSISTENCY_CHECKS",
    "StateSignature",
    "GateProblem",
    "Task",
    "Decision",
    "DEFAULT_TASKS",
    "signature",
    "next_task",
]

CANONICAL_TASKS: tuple[str, ...] = (
    "card",
    "analyze",
    "direction",
    "implement",
    "ab_test",
    "ablate",
    "isa",
    "paired",
    "claim",
    "promote",
    "deliver",
    "sediment",
)

TASK_PHASES: dict[str, str] = {
    "card": "intake",
    "analyze": "profile",
    "direction": "route",
    "implement": "implement",
    "ab_test": "verify",
    "ablate": "verify",
    "isa": "implement",
    "paired": "verify",
    "claim": "sediment",
    "promote": "sediment",
    "deliver": "sediment",
    "sediment": "sediment",
}

PENDING_CANDIDATE_STATUSES: tuple[str, ...] = ("todo", "doing")

SIGNATURE_FIELDS: tuple[str, ...] = (
    "has_spec",
    "has_baseline",
    "has_roofline",
    "has_pending_candidates",
    "has_impl",
    "has_isa",
    "has_records",
    "has_verdict",
    "has_champion",
    "blocked",
    "stopped",
)

_TERMINAL_TASK = "deliver"

@dataclass(frozen=True)
class StateSignature:

    has_spec: bool = False
    has_baseline: bool = False
    has_roofline: bool = False
    has_pending_candidates: bool = False
    has_impl: bool = False
    has_isa: bool = False
    has_records: bool = False
    has_verdict: bool = False
    has_champion: bool = False
    blocked: bool = False
    stopped: bool = False

    def __post_init__(self) -> None:
        for name in SIGNATURE_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ContractError(
                    "StateSignature.%s 必须是布尔，实际 %s"
                    % (name, type(value).__name__)
                )

    def to_dict(self) -> dict[str, bool]:
        return {name: bool(getattr(self, name)) for name in SIGNATURE_FIELDS}

    @classmethod
    def from_dict(cls, raw: Any) -> "StateSignature":
        if not isinstance(raw, Mapping):
            raise ContractError(
                "StateSignature.from_dict 需要 Mapping，实际 %s" % type(raw).__name__
            )
        unknown = sorted(set(raw) - set(SIGNATURE_FIELDS))
        if unknown:
            raise ContractError("StateSignature 未知字段：%r" % (unknown,))
        values = {}
        for name in SIGNATURE_FIELDS:
            value = raw.get(name, False)
            if not isinstance(value, bool):
                raise ContractError(
                    "StateSignature.%s 必须是布尔，实际 %s"
                    % (name, type(value).__name__)
                )
            values[name] = value
        return cls(**values)

def _kind_tuple(value: Any, where: str) -> tuple[ArtifactKind, ...]:
    if value is None:
        return ()
    items = (value,) if isinstance(value, (ArtifactKind, str)) else tuple(value)
    out: list[ArtifactKind] = []
    for item in items:
        if isinstance(item, ArtifactKind):
            out.append(item)
        else:
            out.append(ArtifactKind.parse(item, where=where))
    return tuple(dict.fromkeys(out))

def _text_tuple(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    items = (value,) if isinstance(value, str) else tuple(value)
    out: list[str] = []
    for item in items:
        text = str(item)
        if not text:
            raise ContractError("%s 不能含空字符串" % where)
        out.append(text)
    return tuple(dict.fromkeys(out))

@dataclass(frozen=True)
class Task:

    task_type: str
    phase: str = ""
    purpose: str = ""
    upstream: tuple[ArtifactKind, ...] = ()
    downstream: tuple[ArtifactKind, ...] = ()
    requires: tuple[str, ...] = ()
    command: str = ""
    retry_hint: str = ""
    retryable: bool = True

    def __post_init__(self) -> None:
        if self.task_type not in CANONICAL_TASKS:
            raise ContractError(
                "Task.task_type 必须是 12 类之一：%r" % (self.task_type,)
            )
        if not isinstance(self.phase, str):
            raise ContractError("Task.phase 必须是字符串")
        object.__setattr__(
            self, "upstream", _kind_tuple(self.upstream, "Task.upstream")
        )
        object.__setattr__(
            self, "downstream", _kind_tuple(self.downstream, "Task.downstream")
        )
        object.__setattr__(self, "requires", _text_tuple(self.requires, "Task.requires"))
        for name in ("purpose", "command", "retry_hint"):
            if not isinstance(getattr(self, name), str):
                raise ContractError(
                    "Task.%s 必须是字符串，实际 %s"
                    % (name, type(getattr(self, name)).__name__)
                )
        for name in self.requires:
            if name not in SIGNATURE_FIELDS:
                raise ContractError(
                    "Task.requires 必须引用 StateSignature 字段：%r" % (name,)
                )
        if not isinstance(self.retryable, bool):
            raise ContractError("Task.retryable 必须是布尔")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "phase": self.phase,
            "purpose": self.purpose,
            "upstream": [kind.value for kind in self.upstream],
            "downstream": [kind.value for kind in self.downstream],
            "requires": list(self.requires),
            "command": self.command,
            "retry_hint": self.retry_hint,
            "retryable": self.retryable,
        }

def _make_task(task_type: str, purpose: str, *, upstream: Iterable[Any] = (),
               downstream: Iterable[Any] = (), requires: Iterable[str] = (),
               command: str = "", retry_hint: str = "") -> Task:
    return Task(
        task_type=task_type,
        phase=TASK_PHASES[task_type],
        purpose=purpose,
        upstream=tuple(upstream),
        downstream=tuple(downstream),
        requires=tuple(requires),
        command=command,
        retry_hint=retry_hint,
    )

DEFAULT_TASKS: Mapping[str, Task] = MappingProxyType(
    {
        task.task_type: task
        for task in (
            _make_task(
                "card",
                "建/修复卡面：题面、形状、基准、基线可复核且可 claim",
                upstream=(),
                downstream=(ArtifactKind.SPEC, ArtifactKind.BASELINE_RECEIPT),
                command="python3 -I scripts/op_bootstrap.py --from-task {card}",
                retry_hint="先跑 card_doctor 查卡；卡面契约/基线不可测时不要往下走",
            ),
            _make_task(
                "analyze",
                "把「为什么慢」变成可复核画像：roofline 三数 + binding + 归因证据",
                upstream=(ArtifactKind.SPEC,),
                downstream=(
                    ArtifactKind.ROOFLINE_SNAPSHOT,
                    ArtifactKind.PMC,
                    ArtifactKind.TRACE,
                    ArtifactKind.ISA,
                ),
                command=(
                    "python3 -I Plugins/ops/skills/op-roofline/derive.py "
                    "-C {card} --shape {shape}"
                ),
                retry_hint="先 kernel_trace 看分段占比，再 pmc_counters 定瓶颈轴",
            ),
            _make_task(
                "direction",
                "在已证伪方向与候选池约束下选下一方向，并登记可执行候选",
                upstream=(ArtifactKind.ROOFLINE_SNAPSHOT, ArtifactKind.PMC),
                downstream=(ArtifactKind.DESIGN, ArtifactKind.ROUTE_DECISION),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} next"
                    "（先编辑 candidates.yaml 登记方向）"
                ),
                retry_hint="编辑 candidates.yaml 后重新 next；不对已封方向重试",
            ),
            _make_task(
                "implement",
                "按 plan 落地最小改动实现，注册 variant，并自证 ISA 期望",
                upstream=(ArtifactKind.ROUTE_DECISION, ArtifactKind.PLAN),
                downstream=(
                    ArtifactKind.IMPL_CODE,
                    ArtifactKind.BUILD,
                    ArtifactKind.ISA_SIDECAR,
                ),
                command=(
                    "写 impl 并注册 variant → python3 -I Plugins/ops/engine/loop.py "
                    "-C {card} run {tag}"
                ),
                retry_hint="编译失败先读 build 日志；GPU 争用窗口不要 run",
            ),
            _make_task(
                "ab_test",
                "用引擎口径测出可 claim 的数字并落账本（对照基线，不重复跑同一命令）",
                upstream=(ArtifactKind.IMPL_CODE, ArtifactKind.PLAN),
                downstream=(ArtifactKind.RECEIPTS, ArtifactKind.BENCH, ArtifactKind.VERDICT),
                command="python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}",
                retry_hint="先 measure_mode 核对口径；contended 采样重测，不要 claim",
            ),
            _make_task(
                "ablate",
                "回答「冠军的哪个改动真有效」：逐项消融并落 runs/ablate 记录",
                upstream=(ArtifactKind.RECEIPTS, ArtifactKind.IMPL_CODE),
                downstream=(ArtifactKind.ABLATION,),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} ablate "
                    "--champion {tag}"
                ),
                retry_hint="残差 >30% 先修模型，不要换招",
            ),
            _make_task(
                "isa",
                "证明声明的 low-level 优化真的进了指令流（ISA 对账）",
                upstream=(ArtifactKind.IMPL_CODE, ArtifactKind.BUILD),
                downstream=(ArtifactKind.ISA, ArtifactKind.ISA_SIDECAR),
                command="MCP isa_probe(so_path, kernel)",
                retry_hint="ISA 必须与源码 sha 一致；旧 .ISA/整文件扫描不算证据",
            ),
            _make_task(
                "paired",
                "冠军与上代差异落在噪声内时，用四轮配对复测确认是否真差异",
                upstream=(ArtifactKind.RECEIPTS,),
                downstream=(ArtifactKind.VERDICT,),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} paired "
                    "--control {control} --candidate {candidate}"
                ),
                retry_hint="四轮结论一致才下结论；噪声内可接受 INCONCLUSIVE",
            ),
            _make_task(
                "claim",
                "用五元组与闭环检查裁决冠军是否可 claim（PASS/FAIL）",
                upstream=(ArtifactKind.RECEIPTS, ArtifactKind.VERDICT),
                downstream=(ArtifactKind.VERDICT,),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} claim "
                    "--tag {tag}"
                ),
                retry_hint="不跳过闭环检查；口述「端到端没问题」不算证据",
            ),
            _make_task(
                "promote",
                "把已验证冠军写回 base：base.json / baseline_history / defaults.base 三处一致",
                upstream=(ArtifactKind.VERDICT,),
                downstream=(ArtifactKind.BASELINE_RECEIPT,),
                requires=("has_champion",),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} promote "
                    "--tag {tag}"
                ),
                retry_hint="只晋升 claim PASS 的数字；不覆盖更优历史 base",
            ),
            _make_task(
                "deliver",
                "产出可复现、可 claim 的交付物（bench_std + report）",
                upstream=(ArtifactKind.VERDICT, ArtifactKind.BENCH),
                downstream=(ArtifactKind.BENCH,),
                command=(
                    "python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} "
                    "--bench-std {card}/results/bench_std.json --report {card}/report.md"
                ),
                retry_hint="bench_std 只含 claimable；accuracy.ok 才交付",
            ),
            _make_task(
                "sediment",
                "把本轮结论变成可用知识：mechanism/refuted/brief 更新，方向计数回写",
                upstream=(ArtifactKind.VERDICT, ArtifactKind.RECEIPTS),
                downstream=(ArtifactKind.CLOSED_LOOP,),
                command="MCP distill_knowledge(card={card})",
                retry_hint="新 refute 必须带 mechanism/PMC 引用；不写「试过、慢」",
            ),
        )
    }
)

_ARTIFACT_PREDICATE = PROD.ARTIFACT_PREDICATE

_UPSTREAM_HOW = PROD.UPSTREAM_HOW

_ROUTE_REASON: dict[str, str] = {
    "card": "has_spec=false：卡面契约不完整（或指纹缺失） ⇒ 先建卡/补卡",
    "analyze": "有卡面但 has_roofline=false ⇒ 先做 profile/分析",
    "direction": "无待做候选（has_pending_candidates=false 且未开工） ⇒ 先登记方向/候选",
    "implement": "有候选但 has_impl=false ⇒ 先按候选实现（plan+代码）",
    "isa": "has_isa=false：实现声明了 ISA 期望但对账证据缺失 ⇒ 先做 ISA",
    "ab_test": "has_impl=true 但 has_records=false ⇒ 先用引擎口径测量",
    "ablate": "has_records=true 但 has_verdict=false，冠军已定 ⇒ 先做消融归因",
    "paired": "has_records=true 但 has_verdict=false，冠军未定 ⇒ 先配对复测确认差异",
    "claim": "has_verdict=true 但 has_champion=false ⇒ 先 claim 审计五项",
    "promote": "冠军已定但 has_baseline=false ⇒ 先把冠军写回 base（promote）",
    "deliver": "冠军+base 已就绪且仍有 pending 候选 ⇒ 交付当前最好（deliver）",
    "sediment": "冠军已晋升、候选已耗尽 ⇒ 沉淀知识（sediment）",
}

_BLOCKED_RETRY = "先解决 blocked 里的 rule_id（按 how_to_satisfy 逐条补证据），再重跑 next"

def _route(sig: StateSignature) -> str:
    if sig.stopped:
        return _TERMINAL_TASK
    if not sig.has_spec:
        return "card"
    if not sig.has_roofline:
        return "analyze"
    if (
        not sig.has_pending_candidates
        and not sig.has_impl
        and not sig.has_records
    ):
        return "direction"
    if not sig.has_impl:
        return "implement"
    if not sig.has_isa:
        return "isa"
    if not sig.has_records:
        return "ab_test"
    if not sig.has_verdict:
        return "ablate" if sig.has_champion else "paired"
    if not sig.has_champion:
        return "claim"
    if not sig.has_baseline:
        return "promote"
    if sig.has_pending_candidates:
        return "deliver"
    return "sediment"

def _raw_signature(bb: Blackboard) -> StateSignature:
    problems = bb.spec.validate()
    has_spec = not problems and bool(bb.spec.sha256) and bool(bb.spec.shapes)

    evidence = bb.evidence
    has_baseline = ArtifactKind.BASELINE_RECEIPT in evidence
    has_roofline = bb.roofline is not None or ArtifactKind.ROOFLINE_SNAPSHOT in evidence
    has_pending = any(
        item.status in PENDING_CANDIDATE_STATUSES for item in bb.candidates
    )

    has_impl = (
        ArtifactKind.IMPL_CODE in evidence or ArtifactKind.BUILD in evidence
    )
    sidecar = ArtifactKind.ISA_SIDECAR in evidence
    needs_isa = any(item.isa_expect for item in bb.candidates)
    has_isa = sidecar or (not has_impl) or (not needs_isa)

    has_records = (
        bb.ledger.total > 0
        or bool(bb.history)
        or ArtifactKind.RECEIPTS in evidence
    )
    has_verdict = (
        bb.ledger.accepted > 0
        or ArtifactKind.VERDICT in evidence
        or any(item.decision == "ACCEPTED" for item in bb.history)
    )
    has_champion = bb.best is not None

    stop = bb.stop
    stopped = bool(stop.should_stop) and stop.action != "blocked"

    return StateSignature(
        has_spec=has_spec,
        has_baseline=has_baseline,
        has_roofline=has_roofline,
        has_pending_candidates=has_pending,
        has_impl=has_impl,
        has_isa=has_isa,
        has_records=has_records,
        has_verdict=has_verdict,
        has_champion=has_champion,
        blocked=False,
        stopped=stopped,
    )

INCONSISTENCY_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("state.roofline_without_spec", "has_roofline", "has_spec"),
    ("state.impl_without_spec", "has_impl", "has_spec"),
    ("state.records_without_impl", "has_records", "has_impl"),
    ("state.verdict_without_records", "has_verdict", "has_records"),
    ("state.champion_without_spec", "has_champion", "has_spec"),
    ("state.baseline_without_spec", "has_baseline", "has_spec"),
)

def _inconsistencies(sig: StateSignature) -> tuple[GateProblem, ...]:
    out: list[GateProblem] = []
    for rule_id, left, right in INCONSISTENCY_CHECKS:
        if getattr(sig, left) and not getattr(sig, right):
            out.append(
                rules.make(
                    rule_id,
                    message="%s=true 但 %s=false（状态自相矛盾）" % (left, right),
                    current="%s=%r, %s=%r" % (left, True, right, False),
                    retryable=True,
                )
            )
    return tuple(out)

def _stop_blockers(stop: Any) -> tuple[GateProblem, ...]:
    if getattr(stop, "action", "continue") != "blocked":
        return ()
    reason = str(getattr(stop, "reason", "") or "blocked")
    detail = str(getattr(stop, "detail", "") or "")
    return (
        rules.make(
            "state.blocked",
            message=detail or ("stop_policy 判为 blocked（reason=%s）" % reason),
            current="stop.action=blocked, reason=%s" % reason,
        ),
    )

def _blockers(sig: StateSignature, stop: Any) -> tuple[GateProblem, ...]:
    return tuple(_stop_blockers(stop)) + _inconsistencies(sig)

def signature(bb: Blackboard) -> StateSignature:
    if not isinstance(bb, Blackboard):
        raise TypeError(
            "signature(bb) 需要 pipeline.blackboard.Blackboard，实际 %s"
            % type(bb).__name__
        )
    raw = _raw_signature(bb)
    blockers = _blockers(raw, bb.stop)
    return dataclasses.replace(raw, blocked=bool(blockers))

class _DictSpec:

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

def _as_task(key: Any, spec: Any) -> Task:
    if isinstance(spec, Task):
        return spec
    if isinstance(spec, Mapping):
        spec = _DictSpec(spec)
    task_type = getattr(spec, "task_type", key)
    if hasattr(task_type, "value"):
        task_type = task_type.value
    task_type = str(task_type or "")
    phase = getattr(spec, "phase", "")
    if hasattr(phase, "value"):
        phase = phase.value
    return Task(
        task_type=task_type,
        phase=str(phase or TASK_PHASES.get(task_type, "")),
        purpose=str(getattr(spec, "purpose", "")),
        upstream=tuple(getattr(spec, "upstream", ()) or ()),
        downstream=tuple(getattr(spec, "downstream", ()) or ()),
        requires=tuple(getattr(spec, "requires", ()) or ()),
        command=str(getattr(spec, "command", "") or ""),
        retry_hint=str(getattr(spec, "retry_hint", "") or ""),
        retryable=bool(getattr(spec, "retryable", True)),
    )

def _task_index(tasks: Any) -> Mapping[str, Task]:
    if tasks is None:
        return DEFAULT_TASKS
    if isinstance(tasks, Mapping):
        items = list(tasks.items())
    else:
        items = [(getattr(spec, "task_type", None), spec) for spec in tasks]
    index: dict[str, Task] = {}
    for key, spec in items:
        task = _as_task(key, spec)
        if task.task_type not in CANONICAL_TASKS:
            raise ContractError("tasks 含非法 task_type：%r" % (task.task_type,))
        if task.task_type in index:
            raise ContractError("tasks 重复 task_type：%r" % (task.task_type,))
        index[task.task_type] = task
    missing = [name for name in CANONICAL_TASKS if name not in index]
    if missing:
        raise ContractError("tasks 缺少 12 类 task：%r" % (missing,))
    return MappingProxyType(index)

def _missing_upstream(task: Task, sig: StateSignature) -> tuple[GateProblem, ...]:
    out: list[GateProblem] = []
    seen: set[str] = set()
    for kind in task.upstream:
        predicate = PROD.predicate_for(kind)
        if predicate in seen:
            continue
        seen.add(predicate)
        problem = PROD.upstream_problem(
            kind, signature=sig, retryable=task.retryable
        )
        if problem is not None:
            out.append(problem)
    for predicate in task.requires:
        if getattr(sig, predicate):
            continue
        if predicate in seen:
            continue
        seen.add(predicate)
        out.append(
            rules.make(
                "upstream." + predicate,
                message="task=%s 还要求 %s=true" % (task.task_type, predicate),
                threshold="%s=true" % predicate,
                current="%s=false" % predicate,
                how_to_satisfy=PROD.UPSTREAM_HOW.get(
                    predicate, "先补齐 %s 对应的上游产物" % predicate
                ),
                retryable=task.retryable,
            )
        )
    return tuple(out)

def _render_command(task: Task, target: Any) -> str:
    task_spec = task
    bb = target if isinstance(target, Blackboard) else None
    return CMD.render_command(task.command or "", bb, task_spec)

def _stop_policy_overlay(
    sig: StateSignature, target: Any, stop_policy: Callable[[Any], Any]
) -> tuple[StateSignature, tuple[GateProblem, ...]]:
    result = stop_policy(target)
    if not isinstance(result, Mapping):
        raise TypeError(
            "stop_policy 必须返回 Mapping，实际 %s" % type(result).__name__
        )
    should_stop = bool(result.get("stop"))
    action = str(result.get("action") or ("finish" if should_stop else "continue"))
    raw_reasons = result.get("reasons") or []
    reasons = [str(item) for item in raw_reasons] or [
        str(result.get("reason") or ("stop" if should_stop else "none"))
    ]
    if should_stop and action == "blocked":
        problem = rules.make(
            "stop.blocked",
            message="stop_policy 判为 blocked：%s" % "；".join(reasons),
        )
        return dataclasses.replace(sig, stopped=False, blocked=True), (problem,)
    if should_stop:
        return dataclasses.replace(sig, stopped=True, blocked=False), ()
    return dataclasses.replace(sig, stopped=False, blocked=False), ()

_PURPOSE_GUARDED_TASKS: tuple[str, ...] = ("implement", "claim", "promote")

def _purpose_guard(bb: Any, task_type: str) -> tuple[GateProblem, ...]:
    if task_type not in _PURPOSE_GUARDED_TASKS or not isinstance(bb, Blackboard):
        return ()
    pending = [
        candidate
        for candidate in bb.candidates
        if candidate.status in PENDING_CANDIDATE_STATUSES
    ]
    if not pending:
        return ()
    exempt = [
        candidate for candidate in pending
        if is_exempt_purpose(getattr(candidate, "purpose", ""))
    ]
    normal = [
        candidate for candidate in pending
        if not is_exempt_purpose(getattr(candidate, "purpose", ""))
    ]
    if exempt and not normal:
        names = ", ".join("%s(purpose=%s)" % (item.id, item.purpose) for item in exempt[:3])
        return (
            rules.make(
                "purpose.exempt_candidates",
                message=(
                    "task=%s 面向主张收益，但待做候选只有豁免用途：%s"
                    % (task_type, names)
                ),
                current="performance 候选 0 条 / 豁免候选 %d 条" % len(exempt),
            ),
        )
    return ()

def next_task(
    bb: Any,
    *,
    tasks: Any = None,
    stop_policy: Callable[[Any], Any] | None = None,
) -> Decision:
    if isinstance(bb, StateSignature):
        sig = bb
        stop_target: Any = None
        problems: list[GateProblem] = []
        if stop_policy is not None:
            sig, policy_problems = _stop_policy_overlay(sig, bb, stop_policy)
            problems.extend(policy_problems)
        if sig.blocked and not problems:
            problems.append(
                rules.make(
                    "state.blocked",
                    message="状态被标记为 blocked（调用方未提供 GateProblem 详情）",
                    current="blocked=true",
                )
            )
        problems.extend(_inconsistencies(sig))
        sig = dataclasses.replace(sig, blocked=bool(problems) or sig.blocked)
        command_target: Any = sig
    elif isinstance(bb, Blackboard):
        raw = _raw_signature(bb)
        problems = list(_blockers(raw, bb.stop))
        sig = dataclasses.replace(raw, blocked=bool(problems))
        if stop_policy is not None:
            sig, policy_problems = _stop_policy_overlay(sig, bb, stop_policy)
            problems = list(policy_problems) + (
                [] if policy_problems else list(_inconsistencies(sig))
            )
            sig = dataclasses.replace(sig, blocked=bool(problems) or sig.blocked)
        command_target = bb
    else:
        raise TypeError(
            "next_task(bb) 需要 Blackboard 或 StateSignature，实际 %s"
            % type(bb).__name__
        )

    index = _task_index(tasks)
    task_type = _route(sig)
    task = index[task_type]

    reasons: list[str] = []
    if sig.stopped:
        reasons.append("已判停（stop 最优先）⇒ 只交付/沉淀当前最好，不开新 run")
    elif sig.blocked:
        reasons.append("状态 blocked（优先级高于 card/analyze/…）⇒ 先按 rule_id 补证据，不换方向")
    reasons.append(_ROUTE_REASON[task_type])
    if sig.stopped:
        problems = []
    else:
        problems.extend(_missing_upstream(task, sig))
        problems.extend(_purpose_guard(bb, task_type))
    if problems:
        rule_ids = [problem.rule_id for problem in problems]
        reasons.append(
            "被 %d 项阻塞（rule_id=%s）" % (len(problems), ", ".join(rule_ids))
        )

    command = "" if problems else _render_command(task, command_target)
    if problems:
        retry_hint = problems[0].how_to_satisfy or _BLOCKED_RETRY
    elif sig.stopped:
        retry_hint = "已判停：只交付/沉淀当前最好，不得再开新 run"
    else:
        retry_hint = task.retry_hint

    return Decision(
        task=task,
        blocked=tuple(problems),
        reasons=tuple(reasons),
        command=command,
        retry_hint=retry_hint,
    )

@dataclass(frozen=True)
class Decision:

    task: Task
    blocked: tuple[GateProblem, ...] = ()
    reasons: tuple[str, ...] = ()
    command: str = ""
    retry_hint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.task, Task):
            raise ContractError("Decision.task 必须是 Task")
        problems = self.blocked if isinstance(self.blocked, tuple) else tuple(self.blocked)
        for problem in problems:
            if not isinstance(problem, GateProblem):
                raise ContractError("Decision.blocked 只允许 GateProblem")
        object.__setattr__(self, "blocked", tuple(problems))
        reasons = self.reasons if isinstance(self.reasons, tuple) else tuple(self.reasons)
        if not reasons:
            raise ContractError("Decision.reasons 不能为空（必须写为什么是这一步）")
        for reason in reasons:
            if not isinstance(reason, str) or not reason.strip():
                raise ContractError("Decision.reasons 只能是非空字符串")
            if "\n" in reason or "\r" in reason:
                raise ContractError("Decision.reasons 必须单行：%r" % (reason,))
        object.__setattr__(self, "reasons", tuple(reasons))
        for name in ("command", "retry_hint"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ContractError(
                    "Decision.%s 必须是字符串，实际 %s"
                    % (name, type(value).__name__)
                )
            if "\n" in value or "\r" in value:
                raise ContractError("Decision.%s 必须单行" % name)
        if self.blocked and self.command:
            raise ContractError("Decision 被 blocked 时 command 必须为空（不许带缺证据的动作发货）")

    @property
    def task_type(self) -> str:
        return self.task.task_type

    @property
    def phase(self) -> str:
        return self.task.phase

    @property
    def actionable(self) -> bool:
        return not self.blocked

    @property
    def action_kind(self) -> str:
        if self.blocked:
            return "blocked"
        kind = action_kind_for_task(self.task.task_type)
        return kind.value if kind is not None else ""

    def to_action(self) -> Action:
        return Action(
            kind=ActionKind.parse(self.action_kind, where="Decision.action_kind"),
            reason=self.reasons[0],
            command=self.command,
            task_type=self.task.task_type,
            requires_artifact=self.task.upstream,
            blocked=self.blocked,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "task_type": self.task.task_type,
            "phase": self.task.phase,
            "action_kind": self.action_kind,
            "actionable": self.actionable,
            "blocked": [problem.to_dict() for problem in self.blocked],
            "reasons": list(self.reasons),
            "command": self.command,
            "retry_hint": self.retry_hint,
        }
