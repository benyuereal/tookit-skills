#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pipeline 契约：Stage / Tool / Artifact / Action 的**唯一形状**（P0-D 骨架）。

为什么单独一层
--------------
本仓现在「阶段该产出什么、门该看什么、工具属于哪个阶段」散在四处，互相对不上：
`engine/toolbox.py`（17 条工具）、`engine/mcp_tool_owners.py`（20 条）、
`engine/nextstep.py::_TOOLS_OF_TASK`（6 类 task）、`hooks/ops_gate.py`（14 道门）。
P0-D 先把**形状**钉死成可序列化的 dataclass，P1/P2 再让渲染与调度消费它：

- ``ArtifactKind``  ：产物类型（spec / pmc / isa / trace / plan / ...）
- ``ArtifactRef``   ：一个产物（kind + path + sha256 + ts + producer）
- ``Freshness``     ：新鲜度契约（是否绑源码指纹 + TTL）
- ``ToolSpec``      ：工具注册项（id / mcp_name / stages / collects / freshness / cost / prompt / owner_gate）
- ``StageSpec``     ：阶段契约（requires / tools / produces / gate / fallback / prompt_template）
- ``Fallback``      ：失败回退契约（retry_max / goto / mark_refuted / stop）
- ``Action``        ：引擎的唯一输出（下一步做什么）
- ``BlackboardView``：渲染视图名（brief / status / stage）

三条硬纪律（业主定的，别改）
----------------------------
1. **不 import engine**：只依赖标准库，避免与 ``Plugins/ops/engine/*`` 循环依赖。
2. **全部可 JSON 往返**：每个 dataclass 都有 ``to_dict()`` / ``from_dict()``；
   ``json.dumps(d.to_dict())`` 必须成功；``from_dict`` 必须**拒绝**非法枚举值、
   未知字段与类型错误（宁可炸，不许静默吞掉 typo）。
3. **P0 不接运行时**：``StageSpec.gate`` 只存 gate id（字符串），可调用对象在
   P1/P2 由 pipeline gate 注册表解析 —— 否则 dataclass 不可序列化。

时间戳口径
----------
``ts`` 接受两种写法：引擎账本用的 ``YYYYmmddTHHMMSS``，以及 ISO8601
（``2026-12-06T12:00:00``）；空串表示「未记录」。
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "SCHEMA_VERSION",
    "ContractError",
    "ArtifactKind",
    "ArtifactRef",
    "Freshness",
    "ToolSpec",
    "Fallback",
    "StageSpec",
    "ActionKind",
    "Action",
    "GateProblem",
    "StageId",
    "BlackboardView",
    "Binding",
    "BINDINGS",
    "BINDING_ALIASES",
    "normalize_binding",
    "DENOMINATOR_POLICIES",
    "LEGACY_ROOFLINE",
    "STAGE_ORDER",
    "STAGE_NAMES",
    "STAGE_NAME_TO_ID",
    "stage_id_from_name",
    "COST_LEVELS",
    "ARTIFACT_KINDS",
    "GATE_PROBLEM_FIELDS",
    "GATE_SEVERITIES",
    "GateProblem",
    "NORMAL_PURPOSE",
    "PURPOSES",
    "EXEMPT_PURPOSES",
    "PURPOSE_ALIASES",
    "normalize_purpose",
    "is_exempt_purpose",
    "ACTION_KIND_BY_TASK",
    "action_kind_for_task",
    "validate_stage_specs",
    "dumps",
    "loads",
    # JSON 解析 / 校验助手（pipeline 内部复用，避免每个模块抄一遍）
    "ContractError",
    "is_timestamp",
    "is_filled",
    "is_single_line",
    "is_jsonable",
    "contract_fail",
    "check_mapping",
    "expect_keys",
    "as_str",
    "as_int",
    "as_float",
    "as_bool",
    "as_str_list",
    "as_enum_list",
    "enum_parse",
    "json_copy",
]

#: 契约 schema 版本。**新增字段=次版本；改名/删字段=主版本**（旧 JSON 必须能读）。
SCHEMA_VERSION = 1

#: 工具成本档：只能排序，不能当判据（"expensive" 不等于"不该用"）。
COST_LEVELS = ("cheap", "mid", "expensive")


class ContractError(ValueError):
    """契约不合法：未知枚举 / 缺字段 / 多字段 / 类型错 / JSON 不可序列化。"""


# ---------------------------------------------------------------------------
# 解析与校验小工具（全部 fail-closed）
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")           # ToolSpec.id / mcp_name
_GATE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")         # gate id 允许点号分层
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")           # 只认小写 64 位
_TS_RE = re.compile(
    r"^(?:\d{8}T\d{6}"                                # 20261205T204521
    r"|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[.+-].*)?)$"  # 2026-12-06T12:00:00
)


def is_timestamp(value: str) -> bool:
    """``ts`` 是否合法（``YYYYmmddTHHMMSS`` 或 ISO8601）。空串由调用方自行放行。"""
    return isinstance(value, str) and bool(_TS_RE.match(value))


def contract_fail(where: str, message: str) -> ContractError:
    return ContractError("%s: %s" % (where, message))


def is_filled(value: Any) -> bool:
    """非空字符串（纯空白算空）。"""
    return isinstance(value, str) and bool(value.strip())


def is_single_line(value: str) -> bool:
    return "\n" not in value and "\r" not in value


def check_mapping(raw: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise contract_fail(where, "期望 JSON object，实际 %s" % type(raw).__name__)
    return raw


def expect_keys(
    data: Mapping[str, Any],
    where: str,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> None:
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise contract_fail(where, "未知字段 %s（拒绝静默忽略 typo）" % ", ".join(map(repr, unknown)))
    missing = [key for key in required if key not in data]
    if missing:
        raise contract_fail(where, "缺字段 %s" % ", ".join(map(repr, missing)))


def as_str(raw: Any, where: str) -> str:
    if not isinstance(raw, str):
        raise contract_fail(where, "期望字符串，实际 %s" % type(raw).__name__)
    return raw


def as_int(raw: Any, where: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise contract_fail(where, "期望整数，实际 %s" % type(raw).__name__)
    return raw


def as_float(raw: Any, where: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise contract_fail(where, "期望数字，实际 %s" % type(raw).__name__)
    return float(raw)


def as_bool(raw: Any, where: str) -> bool:
    if not isinstance(raw, bool):
        raise contract_fail(where, "期望布尔，实际 %s" % type(raw).__name__)
    return raw


def as_str_list(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise contract_fail(where, "期望 JSON array，实际 %s" % type(raw).__name__)
    out = []
    for index, item in enumerate(raw):
        out.append(as_str(item, "%s[%d]" % (where, index)))
    return tuple(out)


def as_enum_list(raw: Any, enum_cls: type, where: str) -> tuple[Any, ...]:
    if not isinstance(raw, (list, tuple)):
        raise contract_fail(where, "期望 JSON array，实际 %s" % type(raw).__name__)
    return tuple(
        enum_cls.parse(item, where="%s[%d]" % (where, index))
        for index, item in enumerate(raw)
    )


def enum_parse(enum_cls: type, raw: Any, where: str) -> Any:
    """把 JSON 里的字符串解析成枚举；非法值给出**全部合法值**。"""
    if isinstance(raw, enum_cls):
        return raw
    if not isinstance(raw, str):
        raise contract_fail(where, "期望字符串枚举值，实际 %s" % type(raw).__name__)
    try:
        return enum_cls(raw)
    except ValueError:
        legal = ", ".join(member.value for member in enum_cls)
        raise contract_fail(where, "未知 %s 值 %r（合法值：%s）" % (enum_cls.__name__, raw, legal))


def is_jsonable(value: Any) -> bool:
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return False
    return True


def json_copy(value: Any, where: str) -> Any:
    """payload 归一化成纯 JSON 类型（tuple → list），保证 to_dict 可被 json.dumps。"""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise contract_fail(where, "payload 不是纯 JSON 类型：%s" % exc)



# ---------------------------------------------------------------------------
# GateProblem：所有层（decision / executor / compose / render）唯一的 blocked 形状
# ---------------------------------------------------------------------------
#
# R1 评审 P1-1：以前 decision.GateProblem（7 字段）/ executor.GateProblem（8 字段）
# / compose.ComposeProblem（8 字段）各造一套，字段名与 rule_id 命名空间互不相交；
# 设计 §3.6 与 P4-C（engine/plan/blocked.py）要求对外**五字段**：
#
#     rule_id / threshold / current / how_to_satisfy / retry_hint
#
# 现在在本模块定义一次，其它层只 ``GateProblem = contracts.GateProblem``；
# ``to_dict()`` 只输出这五字段（severity/message/retryable 是内部审计字段，
# 不进对外 blocked JSON —— 对外 JSON 是 agent 和日报消费的契约）。
#
# ``how_to_satisfy`` / ``retry_hint`` 必须是**可执行动作**（"缺证据/被拒" 这种
# 空话等于没说，agent 还得回去读源码 —— attempt-64 实测 55 次读文件）。

#: blocked 条目的对外字段（顺序即 JSON 顺序；= P4-C ``engine/plan/blocked.py::FIELDS``）。
GATE_PROBLEM_FIELDS: tuple[str, ...] = (
    "rule_id",
    "threshold",
    "current",
    "how_to_satisfy",
    "retry_hint",
)

#: ``GateProblem.severity`` 允许值（block 拦派发 / warn 只提示；与 P5-B/P5-E 对齐）。
GATE_SEVERITIES: tuple[str, ...] = ("block", "warn")
_GATE_SEVERITIES = GATE_SEVERITIES
#: rule_id 命名空间：``upstream.*`` / ``state.*`` / ``executor.*`` / ``compose.*`` / ...
_RULE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")


@dataclass(frozen=True)
class GateProblem:
    """一条阻塞项（**五字段对外契约 + 内部审计字段**）。

    必填：``rule_id``；其余四字段可空但**生产方应当填**（测试按 task 断言
    ``how_to_satisfy`` 与 ``retry_hint`` 非空 —— 空话阻塞是历史缺陷）。
    """

    rule_id: str
    threshold: str = ""
    current: str = ""
    how_to_satisfy: str = ""
    retry_hint: str = ""
    #: 内部字段：严重度（block/warn）与给人类看的短说明；不进对外 JSON。
    severity: str = "block"
    message: str = ""
    #: 内部字段：这条阻塞是否值得原地重试（False = 换路线，见设计 §14.4）。
    retryable: bool = True

    def __post_init__(self) -> None:
        if not is_filled(self.rule_id) or not _RULE_RE.match(str(self.rule_id)):
            raise ContractError(
                "GateProblem.rule_id 必须是命名空间小写 id（例 upstream.has_impl）：%r"
                % (self.rule_id,)
            )
        if self.severity not in _GATE_SEVERITIES:
            raise ContractError(
                "GateProblem.severity 必须是 %s 之一：%r"
                % ("/".join(_GATE_SEVERITIES), self.severity)
            )
        for name in GATE_PROBLEM_FIELDS + ("message",):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ContractError(
                    "GateProblem.%s 必须是字符串，实际 %s"
                    % (name, type(value).__name__)
                )
            if "\n" in value or "\r" in value:
                raise ContractError("GateProblem.%s 必须单行" % name)
        if not isinstance(self.retryable, bool):
            raise ContractError("GateProblem.retryable 必须是布尔")

    def to_dict(self) -> dict[str, str]:
        """对外五字段（**唯一** blocked JSON 形状；不要在这里加内部字段）。"""
        return {name: str(getattr(self, name)) for name in GATE_PROBLEM_FIELDS}

    # 兼容旧调用方：to_json 与 to_dict 同义（历史代码两种都出现过）。
    def to_json(self) -> dict[str, str]:
        return self.to_dict()

    def summary(self) -> str:
        """单行审计摘要（给 reasons/notes 用；不进对外 JSON）。"""
        parts = ["rule_id=%s" % self.rule_id]
        if self.message:
            parts.append(self.message)
        if self.current:
            parts.append("current=%s" % self.current)
        return "；".join(parts)

    @classmethod
    def from_dict(cls, raw: Any, *, where: str = "GateProblem") -> "GateProblem":
        """解析 blocked 条目；``rule_id`` 必填，其余缺省为空（兼容 P4-C 五字段）。"""
        data = check_mapping(raw, where)
        unknown = sorted(set(data) - set(GATE_PROBLEM_FIELDS) - {
            "severity", "message", "retryable",
        })
        if unknown:
            raise contract_fail(where, "未知字段：%r" % (unknown,))
        if "rule_id" not in data:
            raise contract_fail(where, "缺少必填字段 rule_id")
        return cls(
            rule_id=as_str(data["rule_id"], where + ".rule_id"),
            threshold=as_str(data.get("threshold", ""), where + ".threshold"),
            current=as_str(data.get("current", ""), where + ".current"),
            how_to_satisfy=as_str(
                data.get("how_to_satisfy", ""), where + ".how_to_satisfy"
            ),
            retry_hint=as_str(data.get("retry_hint", ""), where + ".retry_hint"),
            severity=as_str(data.get("severity", "block"), where + ".severity"),
            message=as_str(data.get("message", ""), where + ".message"),
            retryable=as_bool(data.get("retryable", True), where + ".retryable"),
        )


# ---------------------------------------------------------------------------
# 候选 purpose（P4-B 语义的 pipeline 投影；与 engine/purpose_policy.py 同源）
# ---------------------------------------------------------------------------
#
# P4-B（`wip/p4-purpose` @8ed83ec）封的是这条后门：agent 把想做的实现挂到
# ``purpose: ablation`` / ``calibration`` 上，绕过语言/层门，然后被当成真胜利。
# 语义（engine/purpose_policy.py 原文）：
#
#   · ``performance`` / ``normal``（缺省）—— 正常优化候选，参与 claim/promote/冠军链；
#   · ``ablation`` / ``calibration`` —— 豁免用途，只允许跳过**语言/层级**门，
#     证据与主张面全关（不得成为 implement/claim/promote 的推荐目标）。
#
# 纪律：pipeline 不许 import engine（P0-D 硬纪律），所以这里放**同一份白名单**，
# 由 ``tests/test_purpose_decision.py`` 用 AST 读 ``engine/purpose_policy.py`` 做
# CI 锁断言（P4-B 未合入时该断言 skip；合入后自动生效）。

#: 正常用途的规范值（卡里 ``purpose: performance`` 就是它）。
NORMAL_PURPOSE = "performance"

#: 白名单（加载期只接受这些值；缺省/``normal`` 归一成 ``performance``）。
PURPOSES: tuple[str, ...] = ("performance", "ablation", "calibration")

#: 豁免集：可跳过语言/层级门，但不参与 claim/promote/冠军链。
EXEMPT_PURPOSES: frozenset[str] = frozenset({"ablation", "calibration"})

#: 历史别名 → 规范值（``normal`` 是 ``performance`` 的别名；缺省 = normal）。
PURPOSE_ALIASES: dict[str, str] = {"": NORMAL_PURPOSE, "normal": NORMAL_PURPOSE}


def normalize_purpose(raw: Any) -> str:
    """任意来源的 purpose → 白名单规范值；**非法值返回空串**（调用方告警，不猜）。"""
    text = str(raw or "").strip().lower()
    if text in PURPOSE_ALIASES:
        return PURPOSE_ALIASES[text]
    if text in PURPOSES:
        return text
    return ""


def is_exempt_purpose(raw: Any) -> bool:
    """该 purpose 是否属于豁免集（ablation/calibration）。非法值不算豁免（不猜）。"""
    return normalize_purpose(raw) in EXEMPT_PURPOSES


# ---------------------------------------------------------------------------
# ArtifactKind / StageId / BlackboardView
# ---------------------------------------------------------------------------


class ArtifactKind(str, Enum):
    """产物类型。**新增只能加，不能改名**（改名会让历史黑板上所有 evidence 失效）。

    P2-A（2026-12-06）补齐了 `tools/registry.py::ARTIFACT_KINDS` 里已有、但契约层
    没有对应的 7 种产物（att/stack/bench/ablation/diagnosis/closed_loop/status）——
    否则 P2-B 的 StageSpec `requires/produces` 无法表达这些工具的真实产物。
    """

    SPEC = "spec"                        # 卡面：contract/shapes/bench/baselines
    BASELINE_RECEIPT = "baseline_receipt"  # S0：基线可 claim 的实测
    ROOFLINE_SNAPSHOT = "roofline_snapshot"  # S1：binding/achieved/achievable
    PMC = "pmc"                          # S1：PMC 计数
    ISA = "isa"                          # S1/S4：ISA sidecar（带源码指纹）
    TRACE = "trace"                      # S1：per-kernel 计时
    ATT = "att"                          # S1：指令级 trace（SQTT 等价物）
    STACK = "stack"                      # S1：栈/采样证据
    DESIGN = "design"                    # S2：设计空间/方案
    CALIB = "calib"                      # S3：口径/校准
    ROUTE_DECISION = "route_decision"    # S2 出口
    PLAN = "plan"                        # S3 出口
    IMPL_CODE = "impl_code"              # S4 出口：代码
    BUILD = "build"                      # S4 出口：构建产物
    ISA_SIDECAR = "isa_sidecar"          # S4 出口：ISA 对账证据
    RECEIPTS = "receipts"                # S5 出口：引擎收据
    BENCH = "bench"                      # S5：bench_std / 基准结果
    ABLATION = "ablation"                # S5：消融归因
    DIAGNOSIS = "diagnosis"              # S5：诊断结论
    CLOSED_LOOP = "closed_loop"          # S5：闭环检查
    VERDICT = "verdict"                  # S5 出口：ACCEPTED/REJECTED
    KNOWLEDGE_UPDATE = "knowledge_update"  # S6 出口
    SEDIMENT = "sediment"                # S6：沉积物（brief/refuted 计数）
    STATUS = "status"                    # meta：状态快照（engine_status 等）

    @classmethod
    def parse(cls, raw: Any, *, where: str = "ArtifactKind") -> "ArtifactKind":
        return enum_parse(cls, raw, where)


class StageId(str, Enum):
    """7 个阶段（与设计文档 §6 的 S0–S6 一一对应）。顺序即 ``STAGE_ORDER``。"""

    S0_INTAKE = "s0_intake"
    S1_PROFILE = "s1_profile"
    S2_ROUTE = "s2_route"
    S3_SELECT_PLAN = "s3_select_plan"
    S4_IMPLEMENT = "s4_implement"
    S5_VERIFY = "s5_verify"
    S6_SEDIMENT = "s6_sediment"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "StageId") -> "StageId":
        return enum_parse(cls, raw, where)

    @property
    def short(self) -> str:
        """``s4_implement`` → ``S4``。"""
        return self.value.split("_")[0].upper()


#: 阶段拓扑顺序（只用于排序/展示；真实流转由 scheduler 决定）。
STAGE_ORDER: tuple[StageId, ...] = tuple(StageId)

#: 全部产物类型（文档/校验列表用）。
ARTIFACT_KINDS: tuple[ArtifactKind, ...] = tuple(ArtifactKind)


class BlackboardView(str, Enum):
    """Blackboard 的三种渲染视图；行数上限见 ``blackboard.VIEW_LINE_LIMITS``。"""

    BRIEF = "brief"
    STATUS = "status"
    STAGE = "stage"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "BlackboardView") -> "BlackboardView":
        return enum_parse(cls, raw, where)


# ---------------------------------------------------------------------------
# binding / 分母口径 / stage 别名（**枚举单源**，P1-B 缺口 ①⑤，P2-A 归一）
# ---------------------------------------------------------------------------
#
# 为什么放在 contracts：P1-B 实测两套枚举互不相容 ——
#   · ``blackboard.BINDINGS``（8 值）没有 perf_targets 判出的 ``occupancy`` / ``mixed``
#     ⇒ 真实卡（moe）的 binding 永远渲染成 unknown；
#   · ``perf_targets.BINDING_VALUES``（9 值）没有历史渲染用的 ``dispatch``。
# 解法不是翻译（翻译会掩盖新值），而是**取并集做单源**（10 值）：
# 两个消费方都只许读这一份，越界值一律 unknown（不静默翻译）。
#
# 注意：contracts 不许 import engine（P0-D 硬纪律）。「与 perf_targets 一致」由
# ``Plugins/ops/tests/test_blackboard_fields.py`` 用 AST 读源码做 CI 锁断言，
# 不在运行期 import。


class Binding(str, Enum):
    """roofline 瓶颈类型。**新增只能加，不能改名**（历史 roofline.json 要能读）。"""

    COMPUTE = "compute"
    MEMORY = "memory"
    LATENCY = "latency"
    OCCUPANCY = "occupancy"                  # perf_targets 产出（P1-B 前 Blackboard 没有）
    GRID_QUANTIZATION = "grid_quantization"
    PADDING = "padding"
    GATHER = "gather"
    MIXED = "mixed"                          # perf_targets 产出（多维同时受限）
    DISPATCH = "dispatch"                    # 历史渲染词（旧 brief/status）
    UNKNOWN = "unknown"                      # 证据不足，**不是**一个瓶颈类型

    @classmethod
    def parse(cls, raw: Any, *, where: str = "Binding") -> "Binding":
        return enum_parse(cls, raw, where)


#: binding 合法值（单源；顺序稳定，便于渲染/测试）。
BINDINGS: tuple[str, ...] = tuple(member.value for member in Binding)

#: 历史/外部写法 → 规范 binding 值。只收**已实测出现过**的写法：
#: ``launch`` 来自 ``auto-iteration/references/implementations/validate.py``，
#: ``none``/空串来自「没测出来」的卡（承载为 unknown，不猜）。
BINDING_ALIASES: dict[str, str] = {
    "bandwidth": "memory",
    "memory_bound": "memory",
    "compute_bound": "compute",
    "launch": "dispatch",
    "launch_overhead": "dispatch",
    "grid": "grid_quantization",
    "none": "unknown",
    "": "unknown",
}


def normalize_binding(raw: Any) -> str:
    """任意来源的 binding → 单源枚举值；认不出的一律 ``unknown``（不猜）。

    幂等：``normalize_binding(normalize_binding(x)) == normalize_binding(x)``。
    """
    if isinstance(raw, Binding):
        return raw.value
    text = str(raw or "").strip().lower()
    if text in BINDINGS:
        return text
    return BINDING_ALIASES.get(text, "unknown")


#: achievable（分母）来源枚举（ADR-001 的四个 rank + unknown）。
#: ``legacy_roofline`` 是 P1-B 缺口：旧卡只有 ``roofline.achievable_tf``
#: （rank-3，语义是同形状可达但 quality 可能 unknown），没有对应档位，
#: 以前被承载成 dense_reference（抬高了质量）。现在显式成独立档。
DENOMINATOR_POLICIES: tuple[str, ...] = (
    "same_shape_measured",  # rank-1：roofline_inputs 同形状实测（首选）
    "dense_reference",      # rank-2：roofline.achievable_tf_dense_reference
    "legacy_roofline",      # rank-3：旧 schema roofline.achievable_tf（quality 不提升）
    "pure_compute",         # rank-4：纯算力地板（最弱，必须标注）
    "unknown",              # 分母缺失：显式 unknown，不许 fallback
)

#: rank-3 的规范名（消费方用常量，别手写字符串）。
LEGACY_ROOFLINE = "legacy_roofline"

#: ``tools/registry.py::STAGES`` 的 8 个 stage 名（设计 §6，S3 分 select/plan 两半）。
#: P2-B 的 StageSpec 注册表用这份名字对工具 id 归类；映射到 7 个 :class:`StageId`。
STAGE_NAMES: tuple[str, ...] = (
    "intake", "profile", "route", "select", "plan", "implement", "verify", "sediment",
)

#: stage 名 → 7 阶段 id（select/plan 都是 S3 的两半）。
STAGE_NAME_TO_ID: dict[str, "StageId"] = {
    "intake": StageId.S0_INTAKE,
    "profile": StageId.S1_PROFILE,
    "route": StageId.S2_ROUTE,
    "select": StageId.S3_SELECT_PLAN,
    "plan": StageId.S3_SELECT_PLAN,
    "implement": StageId.S4_IMPLEMENT,
    "verify": StageId.S5_VERIFY,
    "sediment": StageId.S6_SEDIMENT,
}


def stage_id_from_name(raw: Any) -> "StageId | None":
    """stage 名（``intake``…）或 stage id（``s0_intake``…）→ StageId；认不出返回 None。

    不抛异常：调用方（scheduler/registry）自己决定「不认识」要告警还是跳过。
    """
    if isinstance(raw, StageId):
        return raw
    text = str(raw or "").strip().lower()
    if text in STAGE_NAME_TO_ID:
        return STAGE_NAME_TO_ID[text]
    try:
        return StageId.parse(text)
    except ContractError:
        return None


# ---------------------------------------------------------------------------
# Freshness / ArtifactRef
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Freshness:
    """产物新鲜度契约。

    - ``source_sha``：产物必须与源码/构建产物指纹绑定（解决「ISA 早于源码」的过期问题）。
    - ``ttl_s``：0 表示不按时间过期（只按 sha 判）；>0 表示超过该秒数必须重采。
    """

    source_sha: bool = True
    ttl_s: int = 0

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.source_sha, bool):
            problems.append("source_sha 必须是布尔")
        if isinstance(self.ttl_s, bool) or not isinstance(self.ttl_s, int):
            problems.append("ttl_s 必须是整数")
        elif self.ttl_s < 0:
            problems.append("ttl_s 不能为负（0 表示不按时间过期）")
        elif self.ttl_s > 7 * 24 * 3600:
            problems.append("ttl_s 过大（>7 天，等于没过期）")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {"source_sha": bool(self.source_sha), "ttl_s": int(self.ttl_s)}

    @classmethod
    def from_dict(cls, raw: Any) -> "Freshness":
        where = "Freshness"
        data = check_mapping(raw, where)
        expect_keys(data, where, (), ("source_sha", "ttl_s"))
        return cls(
            source_sha=as_bool(data.get("source_sha", True), where + ".source_sha"),
            ttl_s=as_int(data.get("ttl_s", 0), where + ".ttl_s"),
        )


@dataclass(frozen=True)
class ArtifactRef:
    """一个产物引用。路径可以相对仓库/卡，也可以是绝对路径；sha256 是**证据**的身份证。"""

    kind: ArtifactKind
    path: str
    sha256: str = ""
    ts: str = ""
    producer: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ArtifactKind):
            object.__setattr__(
                self, "kind", ArtifactKind.parse(self.kind, where="ArtifactRef.kind")
            )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.kind, ArtifactKind):
            problems.append("kind 必须是 ArtifactKind（收到 %r）" % (self.kind,))
        if not is_filled(self.path):
            problems.append("path 不能为空")
        elif "\x00" in self.path:
            problems.append("path 不能含 NUL")
        else:
            parts = self.path.replace("\\", "/").split("/")
            if ".." in parts:
                problems.append("path 不能含 '..'（拒绝越界引用）")
        if self.sha256:
            if not _SHA256_RE.match(self.sha256):
                problems.append("sha256 必须是 64 位小写十六进制")
        if self.ts and not is_timestamp(self.ts):
            problems.append("ts 格式非法（要 YYYYmmddTHHMMSS 或 ISO8601）：%r" % self.ts)
        if self.producer and not _ID_RE.match(self.producer):
            problems.append("producer 必须是工具 id（小写+下划线）：%r" % self.producer)
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value if isinstance(self.kind, ArtifactKind) else str(self.kind),
            "path": self.path,
            "sha256": self.sha256,
            "ts": self.ts,
            "producer": self.producer,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "ArtifactRef":
        where = "ArtifactRef"
        data = check_mapping(raw, where)
        expect_keys(
            data, where, ("kind", "path"), ("sha256", "ts", "producer")
        )
        return cls(
            kind=ArtifactKind.parse(data["kind"], where=where + ".kind"),
            path=as_str(data["path"], where + ".path"),
            sha256=as_str(data.get("sha256", ""), where + ".sha256"),
            ts=as_str(data.get("ts", ""), where + ".ts"),
            producer=as_str(data.get("producer", ""), where + ".producer"),
        )


# ---------------------------------------------------------------------------
# ToolSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """工具注册项（单一真源；P0-B 的 ``tools/registry.py`` 会按这个形状填 20 条）。"""

    id: str
    mcp_name: str
    stages: tuple[StageId, ...]
    collects: ArtifactKind
    freshness: Freshness = field(default_factory=Freshness)
    cost: str = "mid"
    prompt: str = ""
    owner_gate: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.stages, (list, tuple)):
            object.__setattr__(
                self,
                "stages",
                tuple(
                    member if isinstance(member, StageId)
                    else StageId.parse(member, where="ToolSpec.stages")
                    for member in self.stages
                ),
            )
        if not isinstance(self.collects, ArtifactKind):
            object.__setattr__(
                self, "collects", ArtifactKind.parse(self.collects, where="ToolSpec.collects")
            )
        if not isinstance(self.freshness, Freshness):
            object.__setattr__(
                self, "freshness", Freshness.from_dict(self.freshness)
            )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not is_filled(self.id) or not _ID_RE.match(self.id):
            problems.append("id 必须是 snake_case：%r" % (self.id,))
        if not is_filled(self.mcp_name) or not _ID_RE.match(self.mcp_name):
            problems.append("mcp_name 必须是 snake_case：%r" % (self.mcp_name,))
        if not self.stages:
            problems.append("stages 不能为空（工具必须至少归属一个 stage）")
        elif len(set(self.stages)) != len(self.stages):
            problems.append("stages 有重复项")
        if not isinstance(self.collects, ArtifactKind):
            problems.append("collects 必须是 ArtifactKind")
        problems.extend("freshness." + item for item in self.freshness.validate())
        if self.cost not in COST_LEVELS:
            problems.append("cost 必须是 %s 之一：%r" % ("/".join(COST_LEVELS), self.cost))
        if not is_filled(self.prompt):
            problems.append("prompt 不能为空（必须写「什么时候该用它」）")
        elif not is_single_line(self.prompt):
            problems.append("prompt 必须单行（要进 ≤60 行上下文）")
        if self.owner_gate and not _GATE_RE.match(self.owner_gate):
            problems.append("owner_gate 必须是 gate id（小写+下划线/点）：%r" % (self.owner_gate,))
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "mcp_name": self.mcp_name,
            "stages": [stage.value for stage in self.stages],
            "collects": self.collects.value,
            "freshness": self.freshness.to_dict(),
            "cost": self.cost,
            "prompt": self.prompt,
            "owner_gate": self.owner_gate,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "ToolSpec":
        where = "ToolSpec"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("id", "mcp_name", "stages", "collects"),
            ("freshness", "cost", "prompt", "owner_gate"),
        )
        raw_freshness = data.get("freshness", {})
        return cls(
            id=as_str(data["id"], where + ".id"),
            mcp_name=as_str(data["mcp_name"], where + ".mcp_name"),
            stages=as_enum_list(data["stages"], StageId, where + ".stages"),
            collects=ArtifactKind.parse(data["collects"], where=where + ".collects"),
            freshness=Freshness.from_dict(raw_freshness),
            cost=as_str(data.get("cost", "mid"), where + ".cost"),
            prompt=as_str(data.get("prompt", ""), where + ".prompt"),
            owner_gate=as_str(data.get("owner_gate", ""), where + ".owner_gate"),
        )


# ---------------------------------------------------------------------------
# Fallback / StageSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fallback:
    """失败回退契约：**不允许原地重试到死**（设计文档 §14.4）。

    - ``retry_max``：同 stage 内重试次数上限（带错误信息重试，不是重复同一命令）。
    - ``goto``：仍失败后回到哪个 stage（``None`` 表示不回退，由 ``stop`` 决定终止）。
    - ``mark_refuted``：回退时是否把该做法记为 refuted（防止下一轮重试已证伪方向）。
    - ``stop``：失败即停（只有 S0 契约错误这类「无法继续」才该用）。
    """

    retry_max: int = 0
    goto: StageId | None = None
    mark_refuted: bool = False
    stop: bool = False

    def __post_init__(self) -> None:
        if self.goto is not None and not isinstance(self.goto, StageId):
            object.__setattr__(self, "goto", StageId.parse(self.goto, where="Fallback.goto"))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if isinstance(self.retry_max, bool) or not isinstance(self.retry_max, int):
            problems.append("retry_max 必须是整数")
        elif self.retry_max < 0:
            problems.append("retry_max 不能为负")
        elif self.retry_max > 5:
            problems.append("retry_max 过大（>5 等于没有止损）")
        if self.goto is not None and not isinstance(self.goto, StageId):
            problems.append("goto 必须是 StageId 或 null")
        if not isinstance(self.mark_refuted, bool):
            problems.append("mark_refuted 必须是布尔")
        if not isinstance(self.stop, bool):
            problems.append("stop 必须是布尔")
        if self.stop and self.goto is not None:
            problems.append("stop=true 与 goto 互斥（停了就不该回退）")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "retry_max": self.retry_max,
            "goto": self.goto.value if isinstance(self.goto, StageId) else None,
            "mark_refuted": self.mark_refuted,
            "stop": self.stop,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Fallback":
        where = "Fallback"
        data = check_mapping(raw, where)
        expect_keys(data, where, (), ("retry_max", "goto", "mark_refuted", "stop"))
        goto_raw = data.get("goto")
        return cls(
            retry_max=as_int(data.get("retry_max", 0), where + ".retry_max"),
            goto=None if goto_raw is None else StageId.parse(goto_raw, where=where + ".goto"),
            mark_refuted=as_bool(
                data.get("mark_refuted", False), where + ".mark_refuted"
            ),
            stop=as_bool(data.get("stop", False), where + ".stop"),
        )


@dataclass(frozen=True)
class StageSpec:
    """阶段执行契约（8 个槽位里的 7 个；context 由 blackboard.render 生成）。

    ``gate`` 只存 **gate id**：可调用对象不可 JSON 化，P1/P2 由 gate 注册表按 id
    解析。``prompt_template`` 只存路径，读文件是 scheduler 的事，契约层不碰 IO。
    """

    id: StageId
    purpose: str
    requires: tuple[ArtifactKind, ...]
    tools: tuple[str, ...]
    produces: tuple[ArtifactKind, ...]
    gate: str
    fallback: Fallback
    prompt_template: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, StageId):
            object.__setattr__(self, "id", StageId.parse(self.id, where="StageSpec.id"))
        if isinstance(self.requires, (list, tuple)):
            object.__setattr__(
                self,
                "requires",
                tuple(
                    member if isinstance(member, ArtifactKind)
                    else ArtifactKind.parse(member, where="StageSpec.requires")
                    for member in self.requires
                ),
            )
        if isinstance(self.produces, (list, tuple)):
            object.__setattr__(
                self,
                "produces",
                tuple(
                    member if isinstance(member, ArtifactKind)
                    else ArtifactKind.parse(member, where="StageSpec.produces")
                    for member in self.produces
                ),
            )
        if isinstance(self.tools, (list, tuple)):
            object.__setattr__(self, "tools", tuple(self.tools))
        if not isinstance(self.fallback, Fallback):
            object.__setattr__(
                self, "fallback", Fallback.from_dict(self.fallback)
            )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.id, StageId):
            problems.append("id 必须是 StageId")
        if not is_filled(self.purpose):
            problems.append("purpose 不能为空（一句话职责）")
        elif not is_single_line(self.purpose):
            problems.append("purpose 必须单行")
        elif len(self.purpose) > 120:
            problems.append("purpose 过长（>120 字；长文放 references）")
        for label, values in (("requires", self.requires), ("produces", self.produces)):
            if not values:
                problems.append("%s 不能为空（缺证据不许进下一 stage，也不能什么都不产出）" % label)
            elif len(set(values)) != len(values):
                problems.append("%s 有重复 artifact" % label)
        if len(set(self.tools)) != len(self.tools):
            problems.append("tools 有重复项")
        for index, tool_id in enumerate(self.tools):
            if not is_filled(tool_id) or not _ID_RE.match(tool_id):
                problems.append("tools[%d] 不是合法工具 id：%r" % (index, tool_id))
        if not is_filled(self.gate):
            problems.append("gate 不能为空（出口硬门 id）")
        elif not _GATE_RE.match(self.gate):
            problems.append("gate 必须是 gate id（小写+下划线/点）：%r" % (self.gate,))
        problems.extend("fallback." + item for item in self.fallback.validate())
        if not is_filled(self.prompt_template):
            problems.append("prompt_template 不能为空")
        elif not self.prompt_template.endswith(".md"):
            problems.append("prompt_template 必须是 .md 路径：%r" % (self.prompt_template,))
        elif not is_single_line(self.prompt_template):
            problems.append("prompt_template 必须单行")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id.value,
            "purpose": self.purpose,
            "requires": [kind.value for kind in self.requires],
            "tools": list(self.tools),
            "produces": [kind.value for kind in self.produces],
            "gate": self.gate,
            "fallback": self.fallback.to_dict(),
            "prompt_template": self.prompt_template,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "StageSpec":
        where = "StageSpec"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("id", "purpose", "requires", "tools", "produces", "gate", "fallback", "prompt_template"),
        )
        return cls(
            id=StageId.parse(data["id"], where=where + ".id"),
            purpose=as_str(data["purpose"], where + ".purpose"),
            requires=as_enum_list(
                data["requires"], ArtifactKind, where + ".requires"
            ),
            tools=as_str_list(data["tools"], where + ".tools"),
            produces=as_enum_list(
                data["produces"], ArtifactKind, where + ".produces"
            ),
            gate=as_str(data["gate"], where + ".gate"),
            fallback=Fallback.from_dict(data["fallback"]),
            prompt_template=as_str(
                data["prompt_template"], where + ".prompt_template"
            ),
        )


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


class ActionKind(str, Enum):
    """引擎唯一输出 ``Action`` 的种类。**不允许 LLM 自造新种类**。

    P2-A 补齐 nextstep 的 12 类 task_type（+ fix）所需的动作，P1-B 缺口
    ``action_kinds``：以前 implement/explore/fix/sediment 都映射不了，只能丢成
    ``next_action=None``。新增值只加不改（历史黑板 JSON 要能读）。
    """

    RUN = "run"                # 跑一次实验/测量（必须给 command）
    MEASURE = "measure"        # 只测数（必须给 command）
    ANALYZE = "analyze"        # 用工具分析（给 tool）
    RECORD = "record"          # 落账本（必须给 command）
    FALLBACK = "fallback"      # 回退到上一 stage（必须给 reason）
    FINISH = "finish"          # 结束（达标/预算用尽；必须给 reason）
    BLOCKED = "blocked"        # 卡死（必须给 reason；不许静默丢）
    WAIT = "wait"              # 等外部（GPU 被占等）
    # ---- P2-A：nextstep 12 类 task_type 的动作（只加不改）----
    CARD = "card"              # 建卡/补卡面契约
    EXPLORE = "explore"        # 定方向/探索（nextstep direction 的旧别名）
    IMPLEMENT = "implement"    # 写实现变体
    ABLATE = "ablate"          # 消融归因
    ISA = "isa"                # ISA 证据采集/核对
    PAIRED = "paired"          # 配对复测
    CLAIM = "claim"            # 审计五项/收据
    PROMOTE = "promote"        # 晋升基线
    DELIVER = "deliver"        # 交付报告
    SEDIMENT = "sediment"      # 沉淀知识
    FIX = "fix"                # 修预检问题（异常分支）

    @classmethod
    def parse(cls, raw: Any, *, where: str = "ActionKind") -> "ActionKind":
        return enum_parse(cls, raw, where)

    @classmethod
    def values(cls) -> tuple[str, ...]:
        return tuple(member.value for member in cls)


#: ``nextstep.plan_next()`` 的 task_type / 兼容 action → ActionKind 的**唯一映射表**。
#: 12 类 task_type 见 ``engine/nextstep.py::TASK_TYPES``；``_RUN_ACTIONS`` 的历史别名
#: （ab_test→run、direction→explore、deliver→report）也被覆盖，避免出现第二套映射。
#: ``tests/test_blackboard_fields.py`` 会 AST 读 nextstep.py 断言本表覆盖全部 task_type。
ACTION_KIND_BY_TASK: dict[str, ActionKind] = {
    # 12 类 task_type（ARCH-COORDINATOR §3）
    "card": ActionKind.CARD,
    "analyze": ActionKind.ANALYZE,
    "direction": ActionKind.EXPLORE,
    "implement": ActionKind.IMPLEMENT,
    "ab_test": ActionKind.RUN,
    "ablate": ActionKind.ABLATE,
    "isa": ActionKind.ISA,
    "paired": ActionKind.PAIRED,
    "claim": ActionKind.CLAIM,
    "promote": ActionKind.PROMOTE,
    "deliver": ActionKind.DELIVER,
    "sediment": ActionKind.SEDIMENT,
    # 异常分支 / 旧 action 词
    "fix": ActionKind.FIX,
    "stop": ActionKind.FINISH,
    "blocked": ActionKind.BLOCKED,
    "run": ActionKind.RUN,
    "measure": ActionKind.MEASURE,
    "explore": ActionKind.EXPLORE,
    "report": ActionKind.DELIVER,
    "baseline": ActionKind.RUN,
    "record": ActionKind.RECORD,
    "wait": ActionKind.WAIT,
}


def action_kind_for_task(raw: Any) -> ActionKind | None:
    """task_type/action 字符串 → ActionKind；认不出返回 None（**不猜**）。"""
    if isinstance(raw, ActionKind):
        return raw
    return ACTION_KIND_BY_TASK.get(str(raw or "").strip().lower())


# ---------------------------------------------------------------------------
# GateProblem：next_action.blocked 的元素（唯一真源；decision 从这里 re-export）
# ---------------------------------------------------------------------------
# GateProblem：唯一真源见文件上方的 contracts.GateProblem（FIX1 的 Action.blocked 元素
# 类型与 FIX4 的五字段契约合并；这里不再重复定义类，只保留 Action 的归一化助手）。


def _gate_problem_tuple(raw: Any, where: str) -> tuple[GateProblem, ...]:
    """``Action.blocked`` 归一成 ``GateProblem`` 元组（对象/映射两种写法都收）。"""
    if raw is None:
        return ()
    if isinstance(raw, GateProblem):
        return (raw,)
    if not isinstance(raw, (list, tuple)):
        raise contract_fail(where, "期望 GateProblem 数组")
    out: list[GateProblem] = []
    for index, item in enumerate(raw):
        if isinstance(item, GateProblem):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(GateProblem.from_dict(item))
        else:
            raise contract_fail(
                "%s[%d]" % (where, index), "必须是 GateProblem 或 mapping"
            )
    return tuple(out)


_ACTION_NEEDS_COMMAND = (ActionKind.RUN, ActionKind.MEASURE, ActionKind.RECORD)
_ACTION_NEEDS_REASON = (
    ActionKind.FALLBACK,
    ActionKind.FINISH,
    ActionKind.BLOCKED,
)


@dataclass(frozen=True)
class Action:
    """引擎的下一步（next_action）。它是**唯一输出**：brief/status/stage 都只渲染它。

    P2-A 补两个字段（P1-B 缺口）：
    - ``task_type``：nextstep 的 12 类规范名（可追溯；不参与分派）；
    - ``requires_artifact``：该动作**消费**哪些产物（StageSpec.requires 的运行时版），
      P2-B 的 scheduler 用它判断「这一步的入口证据齐了没有」。

    FIX1 补 ``blocked``（P5-F 报告 S2）：引擎既能给出「下一步做什么」，也能给出
    「为什么现在做不了」（``decision.blocked`` 原样投影）。默认空元组，历史
    ``Action`` JSON（无该字段）仍可读；``render_task_card`` 直接渲染明细，
    不再依赖组合层造只读替身。
    """

    kind: ActionKind
    reason: str
    stage: StageId | None = None
    tool: str = ""
    command: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    task_type: str = ""
    requires_artifact: tuple[ArtifactKind, ...] = ()
    blocked: tuple[GateProblem, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ActionKind):
            object.__setattr__(
                self, "kind", ActionKind.parse(self.kind, where="Action.kind")
            )
        if self.stage is not None and not isinstance(self.stage, StageId):
            object.__setattr__(
                self, "stage", StageId.parse(self.stage, where="Action.stage")
            )
        object.__setattr__(self, "payload", json_copy(dict(self.payload), "Action.payload"))
        if isinstance(self.requires_artifact, (list, tuple)):
            object.__setattr__(
                self,
                "requires_artifact",
                tuple(
                    member if isinstance(member, ArtifactKind)
                    else ArtifactKind.parse(member, where="Action.requires_artifact")
                    for member in self.requires_artifact
                ),
            )
        object.__setattr__(
            self, "blocked", _gate_problem_tuple(self.blocked, "Action.blocked")
        )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.kind, ActionKind):
            problems.append("kind 必须是 ActionKind")
        if not is_filled(self.reason):
            problems.append("reason 不能为空")
        elif not is_single_line(self.reason):
            problems.append("reason 必须单行（要进 ≤60 行上下文）")
        if self.stage is not None and not isinstance(self.stage, StageId):
            problems.append("stage 必须是 StageId 或 null")
        if self.tool and not _ID_RE.match(self.tool):
            problems.append("tool 必须是工具 id：%r" % (self.tool,))
        if self.command:
            if not is_single_line(self.command):
                problems.append("command 必须单行（不许贴多行脚本）")
            if self.command.lstrip() != self.command:
                problems.append("command 不能有前导空白")
        if self.kind in _ACTION_NEEDS_COMMAND and not is_filled(self.command):
            problems.append("kind=%s 必须给 command" % self.kind.value)
        if self.kind in _ACTION_NEEDS_REASON and not is_filled(self.reason):
            problems.append("kind=%s 必须给 reason" % self.kind.value)
        if self.kind in (ActionKind.ANALYZE,) and not self.tool:
            problems.append("kind=analyze 必须给 tool")
        if not is_jsonable(self.payload):
            problems.append("payload 必须是纯 JSON 类型")
        if self.task_type and not _ID_RE.match(self.task_type):
            problems.append("task_type 必须是 snake_case：%r" % (self.task_type,))
        if not isinstance(self.requires_artifact, tuple):
            problems.append("requires_artifact 必须是 ArtifactKind 元组")
        else:
            for index, kind in enumerate(self.requires_artifact):
                if not isinstance(kind, ArtifactKind):
                    problems.append("requires_artifact[%d] 必须是 ArtifactKind" % index)
            if len(set(self.requires_artifact)) != len(self.requires_artifact):
                problems.append("requires_artifact 有重复项")
        if not isinstance(self.blocked, tuple):
            problems.append("blocked 必须是 GateProblem 元组")
        else:
            seen_rules: set[str] = set()
            for index, problem in enumerate(self.blocked):
                if not isinstance(problem, GateProblem):
                    problems.append("blocked[%d] 必须是 GateProblem" % index)
                elif problem.rule_id in seen_rules:
                    problems.append("blocked 有重复 rule_id：%r" % (problem.rule_id,))
                else:
                    seen_rules.add(problem.rule_id)
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "reason": self.reason,
            "stage": self.stage.value if isinstance(self.stage, StageId) else None,
            "tool": self.tool,
            "command": self.command,
            "payload": json_copy(self.payload, "Action.payload"),
            "task_type": self.task_type,
            "requires_artifact": [kind.value for kind in self.requires_artifact],
            "blocked": [problem.to_dict() for problem in self.blocked],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Action":
        where = "Action"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("kind",),
            (
                "reason",
                "stage",
                "tool",
                "command",
                "payload",
                "task_type",
                "requires_artifact",
                "blocked",
            ),
        )
        stage_raw = data.get("stage")
        payload_raw = data.get("payload", {})
        payload = check_mapping(payload_raw, where + ".payload")
        return cls(
            kind=ActionKind.parse(data["kind"], where=where + ".kind"),
            reason=as_str(data.get("reason", ""), where + ".reason"),
            stage=None if stage_raw is None else StageId.parse(stage_raw, where=where + ".stage"),
            tool=as_str(data.get("tool", ""), where + ".tool"),
            command=as_str(data.get("command", ""), where + ".command"),
            payload=dict(payload),
            task_type=as_str(data.get("task_type", ""), where + ".task_type"),
            requires_artifact=as_enum_list(
                data.get("requires_artifact", []), ArtifactKind, where + ".requires_artifact"
            ),
            blocked=_gate_problem_tuple(data.get("blocked", []), where + ".blocked"),
        )


# ---------------------------------------------------------------------------
# 跨对象校验 + 序列化入口
# ---------------------------------------------------------------------------


def validate_stage_specs(
    stages: Iterable[StageSpec],
    tools: Iterable[ToolSpec] | None = None,
) -> list[str]:
    """跨对象校验：stage id 唯一、工具引用存在、fallback.goto 存在且不是自己。

    拓扑（produces 覆盖下游 requires）由 P2 scheduler 负责 —— 真实流转允许跳级/
    回退，这里只查**引用完整性**，不查数据流。
    """
    problems: list[str] = []
    stage_list = list(stages)
    seen: dict[str, int] = {}
    for index, spec in enumerate(stage_list):
        if not isinstance(spec, StageSpec):
            problems.append("stages[%d] 不是 StageSpec" % index)
            continue
        problems.extend("stage[%s].%s" % (spec.id.value, item) for item in spec.validate())
        key = getattr(spec.id, "value", str(spec.id))
        if key in seen:
            problems.append("stage id 重复：%r（第 %d 与第 %d 项）" % (key, seen[key], index))
        seen[key] = index

    tool_list = list(tools) if tools is not None else None
    known_tools: set[str] | None = None
    if tool_list is not None:
        known_tools = set()
        for index, tool in enumerate(tool_list):
            if not isinstance(tool, ToolSpec):
                problems.append("tools[%d] 不是 ToolSpec" % index)
                continue
            problems.extend("tool[%s].%s" % (tool.id, item) for item in tool.validate())
            if tool.id in known_tools:
                problems.append("tool id 重复：%r" % (tool.id,))
            known_tools.add(tool.id)

    for spec in stage_list:
        if not isinstance(spec, StageSpec):
            continue
        if known_tools is not None:
            for tool_id in spec.tools:
                if tool_id not in known_tools:
                    problems.append(
                        "stage[%s].tools 引用了未注册工具 %r" % (spec.id.value, tool_id)
                    )
        goto = spec.fallback.goto if isinstance(spec.fallback, Fallback) else None
        if goto is not None:
            goto_key = goto.value
            if goto_key not in seen:
                problems.append(
                    "stage[%s].fallback.goto 指向不存在的 stage %r"
                    % (spec.id.value, goto_key)
                )
            elif goto_key == spec.id.value:
                problems.append(
                    "stage[%s].fallback.goto 指向自己（原地重试不是回退）" % spec.id.value
                )
    return problems


def dumps(obj: Any, *, indent: int = 2) -> str:
    """``obj.to_dict()`` 的 JSON 文本（UTF-8 中文不转义；测试/文档共用）。"""
    return json.dumps(obj.to_dict(), ensure_ascii=False, indent=indent, sort_keys=False)


def loads(text: str, cls: type) -> Any:
    """``cls.from_dict(json.loads(text))`` 的快捷方式。"""
    return cls.from_dict(json.loads(text))
