#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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

SCHEMA_VERSION = 1

COST_LEVELS = ("cheap", "mid", "expensive")

class ContractError(ValueError):
    pass

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")           # ToolSpec.id / mcp_name
_GATE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")         # gate id 允许点号分层
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")           # 只认小写 64 位
_TS_RE = re.compile(
    r"^(?:\d{8}T\d{6}"                                # 20261205T204521
    r"|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[.+-].*)?)$"  # 2026-12-06T12:00:00
)

def is_timestamp(value: str) -> bool:
    return isinstance(value, str) and bool(_TS_RE.match(value))

def contract_fail(where: str, message: str) -> ContractError:
    return ContractError("%s: %s" % (where, message))

def is_filled(value: Any) -> bool:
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
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise contract_fail(where, "payload 不是纯 JSON 类型：%s" % exc)

GATE_PROBLEM_FIELDS: tuple[str, ...] = (
    "rule_id",
    "threshold",
    "current",
    "how_to_satisfy",
    "retry_hint",
)

GATE_SEVERITIES: tuple[str, ...] = ("block", "warn")
_GATE_SEVERITIES = GATE_SEVERITIES
_RULE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")

@dataclass(frozen=True)
class GateProblem:

    rule_id: str
    threshold: str = ""
    current: str = ""
    how_to_satisfy: str = ""
    retry_hint: str = ""
    severity: str = "block"
    message: str = ""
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
        return {name: str(getattr(self, name)) for name in GATE_PROBLEM_FIELDS}

    def to_json(self) -> dict[str, str]:
        return self.to_dict()

    def summary(self) -> str:
        parts = ["rule_id=%s" % self.rule_id]
        if self.message:
            parts.append(self.message)
        if self.current:
            parts.append("current=%s" % self.current)
        return "；".join(parts)

    @classmethod
    def from_dict(cls, raw: Any, *, where: str = "GateProblem") -> "GateProblem":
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

NORMAL_PURPOSE = "performance"

PURPOSES: tuple[str, ...] = ("performance", "ablation", "calibration")

EXEMPT_PURPOSES: frozenset[str] = frozenset({"ablation", "calibration"})

PURPOSE_ALIASES: dict[str, str] = {"": NORMAL_PURPOSE, "normal": NORMAL_PURPOSE}

def normalize_purpose(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    if text in PURPOSE_ALIASES:
        return PURPOSE_ALIASES[text]
    if text in PURPOSES:
        return text
    return ""

def is_exempt_purpose(raw: Any) -> bool:
    return normalize_purpose(raw) in EXEMPT_PURPOSES

class ArtifactKind(str, Enum):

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
        return self.value.split("_")[0].upper()

STAGE_ORDER: tuple[StageId, ...] = tuple(StageId)

ARTIFACT_KINDS: tuple[ArtifactKind, ...] = tuple(ArtifactKind)

class BlackboardView(str, Enum):

    BRIEF = "brief"
    STATUS = "status"
    STAGE = "stage"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "BlackboardView") -> "BlackboardView":
        return enum_parse(cls, raw, where)

class Binding(str, Enum):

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

BINDINGS: tuple[str, ...] = tuple(member.value for member in Binding)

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
    if isinstance(raw, Binding):
        return raw.value
    text = str(raw or "").strip().lower()
    if text in BINDINGS:
        return text
    return BINDING_ALIASES.get(text, "unknown")

DENOMINATOR_POLICIES: tuple[str, ...] = (
    "same_shape_measured",  # rank-1：roofline_inputs 同形状实测（首选）
    "dense_reference",      # rank-2：roofline.achievable_tf_dense_reference
    "legacy_roofline",      # rank-3：旧 schema roofline.achievable_tf（quality 不提升）
    "pure_compute",         # rank-4：纯算力地板（最弱，必须标注）
    "unknown",              # 分母缺失：显式 unknown，不许 fallback
)

LEGACY_ROOFLINE = "legacy_roofline"

STAGE_NAMES: tuple[str, ...] = (
    "intake", "profile", "route", "select", "plan", "implement", "verify", "sediment",
)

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
    if isinstance(raw, StageId):
        return raw
    text = str(raw or "").strip().lower()
    if text in STAGE_NAME_TO_ID:
        return STAGE_NAME_TO_ID[text]
    try:
        return StageId.parse(text)
    except ContractError:
        return None

@dataclass(frozen=True)
class Freshness:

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

@dataclass(frozen=True)
class ToolSpec:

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

@dataclass(frozen=True)
class Fallback:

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

class ActionKind(str, Enum):

    RUN = "run"                # 跑一次实验/测量（必须给 command）
    MEASURE = "measure"        # 只测数（必须给 command）
    ANALYZE = "analyze"        # 用工具分析（给 tool）
    RECORD = "record"          # 落账本（必须给 command）
    FALLBACK = "fallback"      # 回退到上一 stage（必须给 reason）
    FINISH = "finish"          # 结束（达标/预算用尽；必须给 reason）
    BLOCKED = "blocked"        # 卡死（必须给 reason；不许静默丢）
    WAIT = "wait"              # 等外部（GPU 被占等）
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

ACTION_KIND_BY_TASK: dict[str, ActionKind] = {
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
    if isinstance(raw, ActionKind):
        return raw
    return ACTION_KIND_BY_TASK.get(str(raw or "").strip().lower())

def _gate_problem_tuple(raw: Any, where: str) -> tuple[GateProblem, ...]:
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

def validate_stage_specs(
    stages: Iterable[StageSpec],
    tools: Iterable[ToolSpec] | None = None,
) -> list[str]:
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
    return json.dumps(obj.to_dict(), ensure_ascii=False, indent=indent, sort_keys=False)

def loads(text: str, cls: type) -> Any:
    return cls.from_dict(json.loads(text))
