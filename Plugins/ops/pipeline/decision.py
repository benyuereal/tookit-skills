#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-B：State signature + 决策表 + ``next_task``（**纯函数、唯一路由、不接运行时**）。

本模块把 v2 设计（``docs/design/2026-12-06-pipeline-blackboard-design.md`` §4）
的「State → Decision → Task」落成代码，但**不接入 loop/nextstep/persist/hooks**：

1. :func:`signature`：把 :class:`~pipeline.blackboard.Blackboard` 投影成
   :class:`StateSignature`（11 个布尔）。只读黑板，不读磁盘、不 print、不写。
2. :func:`next_task`：决策表唯一入口，返回 :class:`Decision`；
   同一签名**恰好**返回一个 task（互斥/完备），且幂等（纯函数）。
3. :class:`Decision`：``task + blocked[] + reasons + command + retry_hint``，
   ``to_json()`` 可落盘；``to_action()`` 投影成契约层 :class:`contracts.Action`
   （含 ``blocked``，FIX1）。``blocked`` 的元素是 :class:`contracts.GateProblem`
   （本模块 re-export；P4-C 接真实门谓词后只换生成方）。

决策表优先级（与 task-76 一致，写死在 :func:`_route` 里）：:

    stop > blocked > card > analyze > direction > implement > isa > ab_test
         > ablate/paired > claim > promote > deliver/sediment

设计上的三条取舍（对账结论见 ``docs/design/P5-DECISION-TABLE.md``）：

* **stop 最优先**：已判停 ⇒ 直接 ``deliver``（交付当前最好 + 报告未达标），
  不再做 upstream 校验（收尾动作不允许被“证据缺口”卡死）。
* **blocked 不换 task**：``blocked`` 只给目标 task 挂 ``GateProblem``，
  不改路由结果（设计 §4.2：先补证据，别换方向）。
* **缺 upstream ⇒ ``blocked`` 非空**：路由选出的 task 若其 upstream 谓词
  在当前签名里不成立，``Decision.blocked`` 必须非空且 ``command`` 为空
  （不允许把缺证据的动作发出去）。

明确不做（硬边界）：
- 不 import ``engine/*``（pipeline 层纯度；P5-C 由 loop 调本模块）；
- 不执行工具、不写文件、不 print、不读环境变量；
- 不计算 stop_policy（调用方注入；缺省读 ``Blackboard.stop`` 的已有结果）；
- 不实现真实门谓词（P4-C 的 ``GateProblem`` 由门生成后注入）。
"""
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


# ---------------------------------------------------------------------------
# 常量（不 import engine：12 类 task 是 v2 设计的规范名，与
# nextstep/plan/common.py::TASK_TYPES 相同；一致性由 test_decision_table.py 锁）
# ---------------------------------------------------------------------------

#: 12 类 task_type（顺序即文档表顺序；**不包含** nextstep 的 fix/stop 异常分支）。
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

#: task → phase（仅展示/报表标签，不参与路由与门禁；与设计 §5.3 一致）。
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

#: 「还有待做候选」的状态（todo=待做，doing=正在做）。
PENDING_CANDIDATE_STATUSES: tuple[str, ...] = ("todo", "doing")

#: :class:`StateSignature` 的字段（顺序即 ``to_dict()`` 顺序；测试穷举按此展开）。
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


# ---------------------------------------------------------------------------
# StateSignature
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateSignature:
    """决策表的**唯一输入**（11 个布尔；全部显式，缺数据一律 ``False``）。

    语义约定（**只读事实，不做推断**）：

    ==========================  =================================================
    字段                         真值条件（见 :func:`signature`）
    ==========================  =================================================
    ``has_spec``                卡面契约完整（``CardSpec.validate()`` 干净且带指纹）
    ``has_baseline``            ``BASELINE_RECEIPT`` 证据存在（base.json 可追溯）
    ``has_roofline``            roofline 画像存在（``Blackboard.roofline`` 或证据）
    ``has_pending_candidates``  存在 ``todo``/``doing`` 候选
    ``has_impl``                ``IMPL_CODE``/``BUILD`` 证据存在
    ``has_isa``                 ISA 对账**已完成或本卡不需要**（见 :func:`_raw_signature`）
    ``has_records``             本轮账本有记录（``ledger.total > 0`` 或收据证据）
    ``has_verdict``             有 ACCEPTED*/CALIBRATION_ONLY 级裁决（能 claim 的数）
    ``has_champion``            ``best`` 已定（knowledge/base/账本三源最小值）
    ``blocked``                 状态被显式判 blocked 或状态自相矛盾（见 :func:`_blockers`）
    ``stopped``                 ``stop.should_stop`` 且不是 blocked（stop 最优先）
    ==========================  =================================================

    注意 ``has_isa`` 的「或不需要」：v2 设计 §4.2 第 7 行是「若实现声明了 ISA
    期望」，而 ISA 期望在候选 ``isa_expect`` 里、不在 11 个签名里 —— 所以
    :func:`signature` 把「没有候选项声明 ISA 期望」直接折算成 ``has_isa=True``，
    避免对不需要对账的候选强行插一步 isa。
    """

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

    # -- 序列化 -------------------------------------------------------------

    def to_dict(self) -> dict[str, bool]:
        """稳定顺序的 JSON 形态（``to_dict``/``from_dict`` 对称）。"""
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


# ---------------------------------------------------------------------------
# GateProblem：**唯一真源在 contracts**（FIX1 上移 + FIX4 五字段收敛）
# ---------------------------------------------------------------------------
# ``contracts.GateProblem`` 既是 ``Action.blocked`` 的元素类型（FIX1：P5-F 报告 S2，
# 契约层不能反向 import 决策层），也是 decision/executor/compose/render 共用的
# blocked 形状（FIX4：R1 P1-1，对外五字段 rule_id/threshold/current/how_to_satisfy/
# retry_hint；severity/message/retryable 为内部审计字段）。
# 本模块保留 ``GateProblem`` 名字只为兼容老调用方（== contracts 的同一个类）；
# 规则目录/补齐文案在 ``pipeline.rules.RULES``（未登记 rule_id 直接报错）。


# ---------------------------------------------------------------------------
# Task（P5-B 的临时契约；P5-A 的 task_registry.TaskSpec 接管后可直接注入）
# ---------------------------------------------------------------------------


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
    """一条 task 的最小契约（12 条之一；P5-A 之后由 ``TaskSpec`` 取代）。

    :param upstream: 本 task **消费**的产物（附录 A）；决策时逐项折算成
        :class:`StateSignature` 谓词校验，缺一项 ⇒ ``Decision.blocked`` 非空。
    :param requires: 额外的签名谓词（附录 A 里不是 ``ArtifactKind`` 的上游，
        例如 promote 的「claim PASS」用 ``has_champion`` 代理）。
    :param command: 命令模板（``{card}``/``{task}`` 由 :func:`next_task` 渲染；
        其余 ``<tag>`` 等占位保持原样，由执行器填）。
    """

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


#: 12 条 task 的默认契约（**与 P5-A ``pipeline/task_registry.TASKS`` 逐字段一致**）。
#:
#: R1 P0-6：以前这是「临时真源」，与真实 TaskSpec 漂移 5/12 且没有注入测试；
#: 现在本表按 `tasks/<task>/task.py` 的值维护，``test_design_consistency`` 做
#: 双向门禁（upstream/downstream/command/purpose/phase 全等），漂移即红。
#: 注意：**机器契约的真源仍是 task_registry**；本表只服务「未注入 tasks= 的
#: 兜底调用方」，接线代码必须显式注入 ``tasks=TASKS``（P0-6）。
DEFAULT_TASKS: Mapping[str, Task] = MappingProxyType(
    {
        task.task_type: task
        for task in (
            _make_task(
                "card",
                "建/修复卡面：题面、形状、基准、基线可复核且可 claim",
                # FIX1（P5-F S3）：card 不消费已入库 artifact（SPEC 是产物）。
                # 材料 task.md/reference 在 TaskSpec.external_inputs（不参与 evidence
                # 校验）；FIX4 仍把 SPEC 登记为 producers.EXTERNAL_INPUTS。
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


# ---------------------------------------------------------------------------
# 路由（决策表本体）
# ---------------------------------------------------------------------------

#: task 的 upstream ArtifactKind → StateSignature 谓词。
#:
#: **唯一真源已迁到 ``pipeline.producers.ARTIFACT_PREDICATE``**（FIX4 P0-1：
#: executor 以前用「证据存在性」、decision 用「签名谓词」，同一缺口两套判据）。
#: 这里保留同名别名只为兼容老调用方/老测试（是同一个 Mapping，不是副本）。
_ARTIFACT_PREDICATE = PROD.ARTIFACT_PREDICATE

#: upstream 谓词不成立时的可执行补齐动作（迁到 producers.UPSTREAM_HOW；别名兼容）。
_UPSTREAM_HOW = PROD.UPSTREAM_HOW

#: 每行决策的 reason（单行；写进 Decision.reasons，便于 agent 不读源码也知道为什么）。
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

#: 空命令（blocked 时）也允许的兜底提示。
_BLOCKED_RETRY = "先解决 blocked 里的 rule_id（按 how_to_satisfy 逐条补证据），再重跑 next"


def _route(sig: StateSignature) -> str:
    """决策表：返回**唯一**的 task_type（纯函数，只看 11 个布尔）。

    顺序即优先级（task-76 原文）。``blocked`` 不参与路由（设计 §4.2：
    blocked 只挂问题、不换 task），``stopped`` 在第一位。
    """
    # ① stop 最优先：已判停 ⇒ 交付收尾（不再做 upstream 校验）
    if sig.stopped:
        return _TERMINAL_TASK
    # ② blocked 优先于一切「往前推」的动作，但**不是**路由（见 next_task）
    # ③ card → analyze
    if not sig.has_spec:
        return "card"
    if not sig.has_roofline:
        return "analyze"
    # ④ 还没开工（无候选/无实现/无记录）⇒ direction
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


# ---------------------------------------------------------------------------
# 签名投影（只读 Blackboard）
# ---------------------------------------------------------------------------


def _raw_signature(bb: Blackboard) -> StateSignature:
    """投影 10 个事实布尔（``blocked`` 先置 False，由 :func:`_blockers` 判）。"""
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
    # ISA 的语义是「已对账**或本卡不需要**」：没有实现证据时谈不上缺 ISA；
    # 有实现且候选项声明了 isa_expect 时，才要求 ISA_SIDECAR 存在（v2 设计 §4.2 第 7 行）。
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


#: 状态自相矛盾的判据对（rule_id, 左事实, 右事实）。**测试与代码共用这一份**
#: （R1 P1-3：以前测试的 LEGAL_IMPLIES 与 _inconsistencies 不是同一组）。
INCONSISTENCY_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("state.roofline_without_spec", "has_roofline", "has_spec"),
    ("state.impl_without_spec", "has_impl", "has_spec"),
    ("state.records_without_impl", "has_records", "has_impl"),
    ("state.verdict_without_records", "has_verdict", "has_records"),
    ("state.champion_without_spec", "has_champion", "has_spec"),
    ("state.baseline_without_spec", "has_baseline", "has_spec"),
)


def _inconsistencies(sig: StateSignature) -> tuple[GateProblem, ...]:
    """状态自相矛盾 ⇒ blocked（``blocked`` 优先于 card/analyze/... 的推进）。

    只收**硬矛盾**（前者为真、后者为假且语义上不可能），不把「证据不足」
    误判成矛盾（证据不足按决策表往下走，缺 upstream 时才 blocked）。
    补齐文案统一从 ``pipeline.rules.RULES`` 取（五字段 blocked 契约）。
    """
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
    """``StopState.action == blocked`` ⇒ 一条显式 blocked 问题。"""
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
    """全部阻塞项（状态矛盾 + 显式 stop blocked）；保持稳定顺序。"""
    return tuple(_stop_blockers(stop)) + _inconsistencies(sig)


# ---------------------------------------------------------------------------
# 公共入口：signature
# ---------------------------------------------------------------------------


def signature(bb: Blackboard) -> StateSignature:
    """``Blackboard`` → :class:`StateSignature`（纯函数，只读黑板）。

    不读磁盘/不 print/不改入参；``blocked`` 由「显式 blocked + 状态矛盾」推出。
    """
    if not isinstance(bb, Blackboard):
        raise TypeError(
            "signature(bb) 需要 pipeline.blackboard.Blackboard，实际 %s"
            % type(bb).__name__
        )
    raw = _raw_signature(bb)
    blockers = _blockers(raw, bb.stop)
    return dataclasses.replace(raw, blocked=bool(blockers))


# ---------------------------------------------------------------------------
# task 索引（默认 catalog / P5-A 注入）
# ---------------------------------------------------------------------------


class _DictSpec:
    """把 dict 形态的 task 契约包成只读属性对象（P5-A 接 JSON 测试用）。"""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None


def _as_task(key: Any, spec: Any) -> Task:
    """把 ``Task``/P5-A ``TaskSpec``/dict 统一成 :class:`Task`（不改入参）。"""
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
    """``tasks`` 归一成 ``{task_type: Task}``；缺/多/重名都显式报错（不静默）。"""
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


# ---------------------------------------------------------------------------
# upstream 校验 + 命令渲染
# ---------------------------------------------------------------------------


def _missing_upstream(task: Task, sig: StateSignature) -> tuple[GateProblem, ...]:
    """task.upstream 对应签名谓词不成立 ⇒ upstream 缺口（必 blocked）。

    FIX4 P0-1：
    - 判据统一走 ``producers.upstream_problem``（与 executor 同一份）；
    - **外部输入**（SPEC/definition.json）不要求本会话产出 → 放行（修 card 自锁）；
    - ``how_to_satisfy`` 带生产者（工具/task/引擎），agent 不用读源码反推。
    """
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
    # Task.requires 不是 ArtifactKind（如 has_champion），单独判：规则目录里
    # 只有 upstream.<谓词> 的条目，复用同一批文案。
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
    """渲染命令模板（FIX4 P1-1：与 render/executor 共用 ``pipeline.command``）。

    card 统一渲染成**绝对路径**（``Blackboard.spec.path``）；没有卡路径时保留
    ``{card}`` 占位而不是编一个卡名（R1 P0-4：decision 与 render 曾一个路径一个卡名）。
    """
    task_spec = task
    bb = target if isinstance(target, Blackboard) else None
    return CMD.render_command(task.command or "", bb, task_spec)


# ---------------------------------------------------------------------------
# 公共入口：next_task
# ---------------------------------------------------------------------------


def _stop_policy_overlay(
    sig: StateSignature, target: Any, stop_policy: Callable[[Any], Any]
) -> tuple[StateSignature, tuple[GateProblem, ...]]:
    """调用方注入的 stop_policy（P1-A ``decide()`` 风格）→ 覆盖 stop/blocked。

    只认 ``{"stop": bool, "action": str, "reasons": [...]}``；policy 是停判
    单源，给出后覆盖 ``Blackboard.stop``（P1-A 的语义：policy 说了算）。
    """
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


#: 会「主张收益」的 task（P4-B：豁免用途候选不得成为这些动作的目标）。
_PURPOSE_GUARDED_TASKS: tuple[str, ...] = ("implement", "claim", "promote")


def _purpose_guard(bb: Any, task_type: str) -> tuple[GateProblem, ...]:
    """P4-B 承接：只剩豁免用途（ablation/calibration）候选时阻塞主张类 task。

    只在 ``bb`` 是真实 :class:`Blackboard`（能读 candidates[].purpose）时生效；
    纯签名输入没有候选信息，不做假推断。返回**最多一条**问题（同一条如何补）。
    """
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
    """**唯一路由**：``Blackboard``（或 :class:`StateSignature`）→ :class:`Decision`。

    :param bb: ``pipeline.blackboard.Blackboard``；也接受 :class:`StateSignature`
        （决策表穷举测试/纯路由检查用，此时命令里的卡路径渲染为 ``<card>``）。
    :param tasks: 12 条 task 契约（``{task_type: Task|TaskSpec|dict}``，缺省
        :data:`DEFAULT_TASKS`）。P5-A 的 ``task_registry`` 从这里注入。
    :param stop_policy: 可选的停判函数（P1-A ``decide()`` 风格，入参为 ``bb``）；
        给出后覆盖 ``Blackboard.stop``。
    :return: :class:`Decision`；**不执行工具、不写文件、不 print**。

    判定顺序（写死，见 :func:`_route`）：stop > blocked > card > analyze >
    direction > implement > isa > ab_test > ablate/paired > claim > promote >
    deliver > sediment。``blocked`` 不换 task，只挂 :class:`GateProblem`。
    """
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
        # stop 最优先：不做 upstream 校验（收尾动作不允许被证据缺口卡死）
        problems = []
    else:
        problems.extend(_missing_upstream(task, sig))
        # P4-B 承接（FIX4 P1-2）：豁免用途（ablation/calibration）候选不得被推荐去
        # implement/claim/promote。P4-B 的 next 守卫在 engine 侧（未合入本分支），
        # 这里在决策层补同一语义：只剩豁免候选 ⇒ 阻塞并指向「登记正常候选」。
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


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """``next_task`` 的唯一输出（设计 §3.6）：task + blocked + reasons + command。"""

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

    # -- 便捷视图 -----------------------------------------------------------

    @property
    def task_type(self) -> str:
        return self.task.task_type

    @property
    def phase(self) -> str:
        return self.task.phase

    @property
    def actionable(self) -> bool:
        """没有 blocked ⇒ 可以执行 ``command``（stop 的 deliver 也算可执行）。"""
        return not self.blocked

    @property
    def action_kind(self) -> str:
        """``Decision`` → 契约层 ``ActionKind`` 值（blocked 时显式 ``blocked``）。"""
        if self.blocked:
            return "blocked"
        kind = action_kind_for_task(self.task.task_type)
        return kind.value if kind is not None else ""

    def to_action(self) -> Action:
        """把本轮 Decision 投影成 :class:`contracts.Action`（next_action 的真实形状）。

        FIX1（P5-F 报告 S2）：``Action`` 已有 ``blocked`` 字段，决策层的阻塞明细
        不再需要组合层造只读替身，直接投影即可：

        - ``kind``：走 :func:`contracts.action_kind_for_task` 唯一映射表
          （``Decision.action_kind``；blocked 时显式 ``ActionKind.BLOCKED``）；
        - ``task_type``：12 类规范名（与 ``Decision.task.task_type`` 同源，
          ``TaskSpec`` 差异由组合层按 task_type 解析，本投影不携带 TaskSpec 字段）；
        - ``blocked``：``tuple[GateProblem, ...]`` 原样带（被 blocked 时
          ``Decision.command`` 必为空，由 ``Decision.__post_init__`` 保证）。

        只做**投影**，不补工具/阈值（``Action.validate()`` 的 ``analyze 必须给
        tool`` 等约束仍由调用方/门负责），不写盘、不执行。
        """
        return Action(
            kind=ActionKind.parse(self.action_kind, where="Decision.action_kind"),
            reason=self.reasons[0],
            command=self.command,
            task_type=self.task.task_type,
            requires_artifact=self.task.upstream,
            blocked=self.blocked,
        )

    def to_json(self) -> dict[str, Any]:
        """JSON 可落盘形态（``task_type/phase`` 顶层冗余便于渲染任务卡）。"""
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
