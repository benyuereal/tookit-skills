#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blackboard —— 单一运行时状态 + 三种渲染视图（P0-D 骨架，纯新增）。

为什么要有它
------------
现在跨轮状态散在 7 个来源：`brief` 手写区、`summary`、`stage_prompt` 模板、
`loop.py status`、`knowledge/best_known.json`、`baselines/base.json`、
`roofline.json`。它们各自渲染、各自读数，已经出现过同一个 `achieved_tf`
在 89.67 / 102.49 / 54.73 之间跳变（见 `docs/design/2026-12-06-pipeline-blackboard-design.md`
§1.3 P1）。P0-D 先定义**单一状态对象**，P1 再让 brief/status/stage_prompt 只做
「Blackboard → 文本」的渲染器。

本模块只做三件事
----------------
1. **定义状态**：``Blackboard`` 及子结构（spec / roofline / evidence / candidates /
   history / best / stop / next_action / warnings）全部是 dataclass，可 JSON 往返。
2. **校验**：``Blackboard.validate()`` 返回问题清单（**不抛异常**，便于一次报全）；
   ``raise_if_invalid()`` 才抛 ``ContractError``。
3. **纯渲染**：``render(view)`` / ``Blackboard.render(view)`` 只消费传入对象，
   **不读磁盘、不 print、不改入参**；``view ∈ {brief, status, stage}``。

明确不做（属于别的轨，硬边界）
------------------------------
- **不 import engine / 不重算指标**：``achieved/achievable/binding/denominator`` 的
  口径与一致性断言归 P0-A（ADR-001 `perf_targets.py`）。本模块只承载字段，
  不做 fallback、不在此处判 ``achieved ≤ ceiling ≤ achievable``。
- **不读注册表**：stage 视图里的「入口/出口 artifact + 工具 + 出口门」由调用方
  显式传入 ``StageSpec``（P1 后由 `tools/registry.py` + scheduler 提供）。
- **不接 CLI**：P0-D 不修改 loop/nextstep/persist/hooks/brief，也不写任何文件。
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    BINDINGS,
    DENOMINATOR_POLICIES,
    Action,
    ActionKind,
    ArtifactKind,
    ArtifactRef,
    BlackboardView,
    ContractError,
    StageId,
    StageSpec,
    as_bool,
    as_float,
    as_int,
    as_str,
    as_str_list,
    check_mapping,
    contract_fail,
    expect_keys,
    is_filled,
    is_single_line,
    is_timestamp,
    normalize_binding,
    normalize_purpose,
)

__all__ = [
    "SCHEMA_VERSION",
    "VIEW_LINE_LIMITS",
    "MAX_STAGE_CONTEXT_LINES",
    "BINDINGS",
    "DENOMINATOR_POLICIES",
    "CANDIDATE_LEVELS",
    "CANDIDATE_LEVEL_VALUES",
    "LEVEL_UNKNOWN",
    "CANDIDATE_STATUSES",
    "TRIAL_DECISIONS",
    "BEST_SOURCES",
    "STOP_REASONS",
    "STOP_ACTIONS",
    "CardSpec",
    "RooflineSnapshot",
    "CandidateState",
    "TrialRef",
    "BestKnown",
    "StopState",
    "LedgerSummary",
    "BudgetState",
    "FreshnessState",
    "Blackboard",
    "clip_lines",
    "render",
]

#: Blackboard JSON schema 版本（与 contracts.SCHEMA_VERSION 独立演进）。
#:
#: P2-A 2：新增 ledger / budget / freshness / stage_spec / stage_spec_source
#: 字段与 CandidateState.refutes / BestKnown.runnable / StopState.directive(s)。
#: **只加字段**，旧 JSON（schema=1）继续可读，所以 SCHEMA_VERSION 仍是 1；
#: 读到 schema>1 的 JSON 仍按「不支持」拒绝（前向不兼容显式炸）。
SCHEMA_VERSION = 1

#: 每种视图的行数硬上限。**stage 必须 ≤60**（设计文档 §3.7「上下文切片 ≤60 行」）。
VIEW_LINE_LIMITS: dict[str, int] = {"brief": 60, "status": 40, "stage": 60}

#: stage 上下文行数上限（业主设计原则第 7 条：每 stage 注入 ≤60 行）。
MAX_STAGE_CONTEXT_LINES = 60

#: ``BINDINGS`` / ``DENOMINATOR_POLICIES`` 的唯一真源在 :mod:`pipeline.contracts`
#: （P1-B 缺口 ①⑤ 的修法：两套 binding 枚举取并集后单源化；contracts 不 import engine，
#: 与 perf_targets 的一致性由 CI 用 AST 读源码锁）。这里 re-export 只是兼容旧 import。

#: 候选级别（沿用 escalation 的 P0–P4 词表，不新造词）。
CANDIDATE_LEVELS = ("P0", "P1", "P2", "P3", "P4")

#: 级别缺失时的显式值。P1-B 实测 moe 9/22、flash 9/13 条候选没有 ``level``：
#: 以前一律跳过（候选数比旧 brief 少），P2-A 改成**承载为 unknown**（不编级别）
#: —— 候选不能因为缺一个升级预算键就从黑板消失。
LEVEL_UNKNOWN = "unknown"

#: ``CandidateState.level`` 的合法值（P0–P4 + 显式 unknown）。
CANDIDATE_LEVEL_VALUES = CANDIDATE_LEVELS + (LEVEL_UNKNOWN,)

#: 候选状态。
CANDIDATE_STATUSES = ("todo", "doing", "accepted", "refuted", "stalled", "dead")

#: trial 判定（与 loop.py 的账本 decisions 对齐）。
TRIAL_DECISIONS = ("ACCEPTED", "REJECTED", "INCONCLUSIVE")

#: 最好成绩来源。``card-knowledge`` 不是本轮证据（见 knowledge/evidence 分离）。
BEST_SOURCES = ("loop", "card-knowledge", "receipt")

#: 停止原因（由 P1 的 stop_policy 计算；v0 只承载）。
STOP_REASONS = ("none", "achieved", "budget", "stagnation", "all_directions_dead", "blocked")

#: 停止动作。
STOP_ACTIONS = ("continue", "finish", "goto_route", "blocked")

#: 名称类字段（卡名/形状名）允许小写字母数字与 ``._-``（如 ``op-moe-layer-l1``）。
_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]*$"

#: isa_expect 的写法：``mfma>=1`` / ``v_fmfa==0`` / ``ds_read``。
_ISA_EXPECT_PATTERN = r"^[a-z][a-z0-9_]*(?:[<>=]+[0-9]+)?$"



# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _as_name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not re.match(_NAME_PATTERN, value):
        raise contract_fail(where, "名称只能是小写字母/数字/._-：%r" % (value,))
    return value


def _as_list(raw: Any, where: str) -> list[Any]:
    if not isinstance(raw, (list, tuple)):
        raise contract_fail(where, "期望 JSON array，实际 %s" % type(raw).__name__)
    return list(raw)


def _problems(prefix: str, items: Iterable[str]) -> list[str]:
    return ["%s.%s" % (prefix, item) for item in items]


def _dash(value: Any) -> str:
    if value is None:
        return "—"
    text = str(value)
    return text if text.strip() else "—"


def _fmt_ms(ms: Any) -> str:
    if ms is None:
        return "—"
    text = ("%.5f" % float(ms)).rstrip("0").rstrip(".")
    return (text or "0") + " ms"


def _fmt_us(ms: Any) -> str:
    if ms is None:
        return "—"
    return "%.1f µs" % (float(ms) * 1000.0)


def _fmt_pct(ratio: Any) -> str:
    if ratio is None:
        return "—"
    return "%.1f%%" % (float(ratio) * 100.0)


def _short_sha(sha: str) -> str:
    return sha[:8] if sha else "—"


# ---------------------------------------------------------------------------
# 子结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CardSpec:
    """卡面数据（contract / shapes / bench / baselines）的指纹与路径。

    只存「题面是什么」，不存运行态；重算/落盘都是 P1 之后的事。
    """

    card: str
    shapes: tuple[str, ...]
    sha256: str = ""
    path: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.shapes, str):
            object.__setattr__(self, "shapes", (self.shapes,))
        elif isinstance(self.shapes, (list, tuple)):
            object.__setattr__(self, "shapes", tuple(self.shapes))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not _is_name(self.card):
            problems.append("card 必须是卡名（小写字母/数字/._-）：%r" % (self.card,))
        if not self.shapes:
            problems.append("shapes 不能为空（至少一档）")
        elif len(set(self.shapes)) != len(self.shapes):
            problems.append("shapes 有重复档位")
        if self.sha256 and not _is_sha256(self.sha256):
            problems.append("sha256 必须是 64 位小写十六进制")
        if self.path:
            if "\x00" in self.path:
                problems.append("path 不能含 NUL")
            elif ".." in self.path.replace("\\", "/").split("/"):
                problems.append("path 不能含 '..'")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "card": self.card,
            "shapes": list(self.shapes),
            "sha256": self.sha256,
            "path": self.path,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "CardSpec":
        where = "CardSpec"
        data = check_mapping(raw, where)
        expect_keys(data, where, ("card", "shapes"), ("sha256", "path"))
        return cls(
            card=_as_name(data["card"], where + ".card"),
            shapes=as_str_list(data["shapes"], where + ".shapes"),
            sha256=as_str(data.get("sha256", ""), where + ".sha256"),
            path=as_str(data.get("path", ""), where + ".path"),
        )


def _is_sha256(value: str) -> bool:
    return isinstance(value, str) and bool(re.match(r"^[0-9a-f]{64}$", value))


@dataclass(frozen=True)
class RooflineSnapshot:
    """瓶颈画像快照。**只承载 P0-A 算好的字段，本模块不重算、不 fallback。**

    - ``binding``：bindings 枚举之一；``unknown`` 表示证据不足。
    - ``denominator_policy``：``achievable_tf`` 的来源；``unknown`` 时
      ``achievable_tf`` 必须为 ``None``（不许拿一个不一致的数充数）。
    - 三轴相对关系（``achieved ≤ ceiling ≤ achievable``）由 P0-A 的
      ``tests/test_roofline_consistency.py`` 断言，不在此重复判。
    """

    binding: str
    denominator_policy: str
    achieved_tf: float | None = None
    achievable_tf: float | None = None
    ceiling_tf: float | None = None
    measured_ms: float | None = None
    artifact: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if isinstance(self.artifact, dict):
            object.__setattr__(self, "artifact", ArtifactRef.from_dict(self.artifact))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.binding not in BINDINGS:
            problems.append("binding 必须是 %s 之一：%r" % ("/".join(BINDINGS), self.binding))
        if self.denominator_policy not in DENOMINATOR_POLICIES:
            problems.append(
                "denominator_policy 必须是 %s 之一：%r"
                % ("/".join(DENOMINATOR_POLICIES), self.denominator_policy)
            )
        for name in ("achieved_tf", "achievable_tf", "ceiling_tf"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append("%s 必须是数字或 null" % name)
            elif float(value) < 0:
                problems.append("%s 不能为负" % name)
        if self.denominator_policy != "unknown" and self.achievable_tf is None:
            problems.append(
                "denominator_policy=%s 时 achievable_tf 不能为 null（分母缺失请显式写 unknown）"
                % self.denominator_policy
            )
        if self.denominator_policy == "unknown" and self.achievable_tf is not None:
            problems.append("denominator_policy=unknown 时 achievable_tf 必须为 null（禁止 fallback）")
        if self.measured_ms is not None:
            if isinstance(self.measured_ms, bool) or not isinstance(self.measured_ms, (int, float)):
                problems.append("measured_ms 必须是数字或 null")
            elif float(self.measured_ms) <= 0:
                problems.append("measured_ms 必须 > 0")
        if self.artifact is not None:
            if not isinstance(self.artifact, ArtifactRef):
                problems.append("artifact 必须是 ArtifactRef 或 null")
            else:
                if self.artifact.kind is not ArtifactKind.ROOFLINE_SNAPSHOT:
                    problems.append("artifact.kind 必须是 roofline_snapshot")
                problems.extend(_problems("artifact", self.artifact.validate()))
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "binding": self.binding,
            "denominator_policy": self.denominator_policy,
            "achieved_tf": self.achieved_tf,
            "achievable_tf": self.achievable_tf,
            "ceiling_tf": self.ceiling_tf,
            "measured_ms": self.measured_ms,
            "artifact": None if self.artifact is None else self.artifact.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "RooflineSnapshot":
        where = "RooflineSnapshot"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("binding", "denominator_policy"),
            ("achieved_tf", "achievable_tf", "ceiling_tf", "measured_ms", "artifact"),
        )

        def _opt_float(key: str) -> float | None:
            value = data.get(key)
            return None if value is None else as_float(value, where + "." + key)

        artifact_raw = data.get("artifact")
        return cls(
            binding=as_str(data["binding"], where + ".binding"),
            denominator_policy=as_str(
                data["denominator_policy"], where + ".denominator_policy"
            ),
            achieved_tf=_opt_float("achieved_tf"),
            achievable_tf=_opt_float("achievable_tf"),
            ceiling_tf=_opt_float("ceiling_tf"),
            measured_ms=_opt_float("measured_ms"),
            artifact=None if artifact_raw is None else ArtifactRef.from_dict(artifact_raw),
        )


@dataclass(frozen=True)
class CandidateState:
    """候选池里的一条（candidates.yaml 的运行时投影）。

    P1-B 缺口：
    - ``refutes``：方向/候选被机制性证伪的次数（旧 brief 的「已封方向」带计数，
      以前只保留方向名）；
    - ``level``：缺 level 的候选以前被整条跳过（moe 9/22、flash 9/13），现在
      承载为 :data:`LEVEL_UNKNOWN`（不编级别，但也不丢候选）。

    FIX4 P1-2（P4-B 承接）：``purpose``。P4-B（``wip/p4-purpose @8ed83ec``）封的是
    「把想做的实现挂到 ablation/calibration 上绕过门禁」这条后门；它的 next 守卫
    要求「豁免用途候选不得被推荐成 implement/claim/promote」。Blackboard 以前
    没有 purpose 字段 ⇒ 接线后守卫必丢（R1 P0-7）。现在候选自带 purpose，
    ``decision.next_task`` 用它做后置守卫（``purpose.exempt_candidates``）。
    """

    id: str
    level: str = LEVEL_UNKNOWN
    direction: str = ""
    status: str = "todo"
    expect: str = ""
    cost: str = "mid"
    isa_expect: tuple[str, ...] = ()
    refutes: int = 0
    #: 候选用途（P4-B）：``performance``（缺省）/ ``ablation`` / ``calibration``。
    #: 空串 = 卡里没写（按 normal=performance 处理，不猜成豁免）。
    purpose: str = "performance"

    def __post_init__(self) -> None:
        if isinstance(self.isa_expect, str):
            object.__setattr__(self, "isa_expect", (self.isa_expect,))
        elif isinstance(self.isa_expect, (list, tuple)):
            object.__setattr__(self, "isa_expect", tuple(self.isa_expect))
        if not self.direction:
            object.__setattr__(self, "direction", "unspecified")
        object.__setattr__(
            self, "purpose", normalize_purpose(getattr(self, "purpose", ""))
        )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not is_filled(self.id) or not _is_name(self.id):
            problems.append("id 必须是小写字母/数字/._-：%r" % (self.id,))
        if self.level not in CANDIDATE_LEVEL_VALUES:
            problems.append(
                "level 必须是 %s 之一：%r"
                % ("/".join(CANDIDATE_LEVEL_VALUES), self.level)
            )
        if self.status not in CANDIDATE_STATUSES:
            problems.append(
                "status 必须是 %s 之一：%r" % ("/".join(CANDIDATE_STATUSES), self.status)
            )
        if not is_filled(self.direction):
            problems.append("direction 不能为空")
        elif not is_single_line(self.direction):
            problems.append("direction 必须单行")
        if self.expect and not is_single_line(self.expect):
            problems.append("expect 必须单行")
        if self.cost not in ("cheap", "mid", "expensive"):
            problems.append("cost 必须是 cheap/mid/expensive：%r" % (self.cost,))
        for item in self.isa_expect:
            if not isinstance(item, str) or not re.match(_ISA_EXPECT_PATTERN, item):
                problems.append("isa_expect 项非法（例：mfma>=1）：%r" % (item,))
        if len(set(self.isa_expect)) != len(self.isa_expect):
            problems.append("isa_expect 有重复项")
        if self.purpose not in ("performance", "ablation", "calibration"):
            problems.append(
                "purpose 必须是 performance/ablation/calibration 之一：%r"
                % (self.purpose,)
            )
        if isinstance(self.refutes, bool) or not isinstance(self.refutes, int):
            problems.append("refutes 必须是整数")
        elif self.refutes < 0:
            problems.append("refutes 不能为负")
        elif self.refutes > 1000:
            problems.append("refutes 超出合理范围 [0, 1000]：%r" % (self.refutes,))
        return problems

    @property
    def level_known(self) -> bool:
        """级别是否已知（``unknown`` 是显式缺失，不是 P0–P4 之一）。"""
        return self.level != LEVEL_UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level,
            "direction": self.direction,
            "status": self.status,
            "expect": self.expect,
            "cost": self.cost,
            "isa_expect": list(self.isa_expect),
            "refutes": self.refutes,
            "purpose": self.purpose,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "CandidateState":
        where = "CandidateState"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("id",),
            ("level", "direction", "status", "expect", "cost", "isa_expect",
             "refutes", "purpose"),
        )
        return cls(
            id=as_str(data["id"], where + ".id"),
            level=as_str(data.get("level", LEVEL_UNKNOWN), where + ".level"),
            direction=as_str(data.get("direction", ""), where + ".direction"),
            status=as_str(data.get("status", "todo"), where + ".status"),
            expect=as_str(data.get("expect", ""), where + ".expect"),
            cost=as_str(data.get("cost", "mid"), where + ".cost"),
            isa_expect=as_str_list(data.get("isa_expect", []), where + ".isa_expect"),
            refutes=as_int(data.get("refutes", 0), where + ".refutes"),
            purpose=as_str(data.get("purpose", "performance"), where + ".purpose"),
        )


@dataclass(frozen=True)
class TrialRef:
    """账本里一次 trial 的摘要（最近 N 次进黑板的压缩形态，不是账本本体）。"""

    tag: str
    decision: str
    strategy: str = ""
    cand_ms: float | None = None
    base_ms: float | None = None
    delta_ratio: float | None = None
    shape: str = ""
    ts: str = ""
    candidate_id: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not is_filled(self.tag):
            problems.append("tag 不能为空")
        elif not is_single_line(self.tag):
            problems.append("tag 必须单行")
        if self.decision not in TRIAL_DECISIONS:
            problems.append(
                "decision 必须是 %s 之一：%r" % ("/".join(TRIAL_DECISIONS), self.decision)
            )
        if self.strategy and not is_single_line(self.strategy):
            problems.append("strategy 必须单行")
        if self.shape and not is_single_line(self.shape):
            problems.append("shape 必须单行")
        if self.ts and not is_timestamp(self.ts):
            problems.append("ts 格式非法：%r" % (self.ts,))
        for name in ("cand_ms", "base_ms"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append("%s 必须是数字或 null" % name)
            elif float(value) <= 0:
                problems.append("%s 必须 > 0" % name)
        if self.delta_ratio is not None:
            if isinstance(self.delta_ratio, bool) or not isinstance(self.delta_ratio, (int, float)):
                problems.append("delta_ratio 必须是数字或 null")
            elif not (-1.0 <= float(self.delta_ratio) <= 10.0):
                problems.append("delta_ratio 超出合理范围 [-1, 10]：%r" % (self.delta_ratio,))
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "decision": self.decision,
            "strategy": self.strategy,
            "cand_ms": self.cand_ms,
            "base_ms": self.base_ms,
            "delta_ratio": self.delta_ratio,
            "shape": self.shape,
            "ts": self.ts,
            "candidate_id": self.candidate_id,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "TrialRef":
        where = "TrialRef"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("tag", "decision"),
            ("strategy", "cand_ms", "base_ms", "delta_ratio", "shape", "ts", "candidate_id"),
        )

        def _opt_float(key: str) -> float | None:
            value = data.get(key)
            return None if value is None else as_float(value, where + "." + key)

        return cls(
            tag=as_str(data["tag"], where + ".tag"),
            decision=as_str(data["decision"], where + ".decision"),
            strategy=as_str(data.get("strategy", ""), where + ".strategy"),
            cand_ms=_opt_float("cand_ms"),
            base_ms=_opt_float("base_ms"),
            delta_ratio=_opt_float("delta_ratio"),
            shape=as_str(data.get("shape", ""), where + ".shape"),
            ts=as_str(data.get("ts", ""), where + ".ts"),
            candidate_id=as_str(data.get("candidate_id", ""), where + ".candidate_id"),
        )


@dataclass(frozen=True)
class BestKnown:
    """当前冠军（必须**比本轮账本更权威或同等权威**；是不是本轮证据由消费方判）。

    ``runnable``（P1-B 缺口 ``variant_runnability``）：冠军实现是否在当前源码里
    可运行（``_common.py::VARIANTS`` 注册且候选队列有对应项）。``None`` = 没有
    判据（卡里没有 ``_common.py`` / 数据不足），不是「不可运行」。
    """

    tag: str
    shape: str
    ms: float
    iters: int = 0
    sha256: str = ""
    source: str = "loop"
    ts: str = ""
    runnable: bool | None = None

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not is_filled(self.tag):
            problems.append("tag 不能为空")
        if not is_filled(self.shape):
            problems.append("shape 不能为空")
        if isinstance(self.ms, bool) or not isinstance(self.ms, (int, float)):
            problems.append("ms 必须是数字")
        elif float(self.ms) <= 0:
            problems.append("ms 必须 > 0")
        if isinstance(self.iters, bool) or not isinstance(self.iters, int):
            problems.append("iters 必须是整数")
        elif not (0 <= self.iters <= 100000):
            problems.append("iters 超出合理范围 [0, 100000]")
        if self.sha256 and not _is_sha256(self.sha256):
            problems.append("sha256 必须是 64 位小写十六进制")
        if self.source not in BEST_SOURCES:
            problems.append("source 必须是 %s 之一：%r" % ("/".join(BEST_SOURCES), self.source))
        if self.ts and not is_timestamp(self.ts):
            problems.append("ts 格式非法：%r" % (self.ts,))
        if self.runnable is not None and not isinstance(self.runnable, bool):
            problems.append("runnable 必须是布尔或 null（null=没有判据，不是不可运行）")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "shape": self.shape,
            "ms": self.ms,
            "iters": self.iters,
            "sha256": self.sha256,
            "source": self.source,
            "ts": self.ts,
            "runnable": self.runnable,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "BestKnown":
        where = "BestKnown"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("tag", "shape", "ms"),
            ("iters", "sha256", "source", "ts", "runnable"),
        )
        runnable_raw = data.get("runnable")
        if runnable_raw is not None and not isinstance(runnable_raw, bool):
            raise contract_fail(where + ".runnable", "期望布尔或 null，实际 %s"
                                % type(runnable_raw).__name__)
        return cls(
            tag=as_str(data["tag"], where + ".tag"),
            shape=as_str(data["shape"], where + ".shape"),
            ms=as_float(data["ms"], where + ".ms"),
            iters=as_int(data.get("iters", 0), where + ".iters"),
            sha256=as_str(data.get("sha256", ""), where + ".sha256"),
            source=as_str(data.get("source", "loop"), where + ".source"),
            ts=as_str(data.get("ts", ""), where + ".ts"),
            runnable=runnable_raw,
        )


@dataclass(frozen=True)
class StopState:
    """停止判定的**结果**（谁算的：P1 的 stop_policy；本模块只承载与校验一致性）。

    P2-A 补 P1-B 缺口 ``stop_policy``：P1-A ``stop_policy.decide()`` 的细粒度动作
    （``change_route`` / ``change_language`` / ``change_algorithm`` / ``next_candidate``
    / ``run_engine_first`` / ``wrap_up`` / ``deliver`` / ``sediment`` …）不能塞进
    ``action``（P0-D 校验器要求「不停 ⇒ action=continue」），所以单独承载在
    ``directive`` / ``directives``：``action`` 是枚举，``directive`` 是建议。
    """

    should_stop: bool = False
    reason: str = "none"
    action: str = "continue"
    detail: str = ""
    directive: str = ""
    directives: tuple[str, ...] = ()
    target_level: str = ""
    target_language: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.directives, str):
            object.__setattr__(self, "directives", (self.directives,))
        elif isinstance(self.directives, (list, tuple)):
            object.__setattr__(self, "directives", tuple(self.directives))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.should_stop, bool):
            problems.append("should_stop 必须是布尔")
        if self.reason not in STOP_REASONS:
            problems.append("reason 必须是 %s 之一：%r" % ("/".join(STOP_REASONS), self.reason))
        if self.action not in STOP_ACTIONS:
            problems.append("action 必须是 %s 之一：%r" % ("/".join(STOP_ACTIONS), self.action))
        if isinstance(self.should_stop, bool):
            if self.should_stop and self.action == "continue":
                problems.append("should_stop=true 时 action 不能是 continue")
            if not self.should_stop and self.action != "continue":
                problems.append("should_stop=false 时 action 必须是 continue")
            if self.reason == "none" and self.should_stop:
                problems.append("should_stop=true 时必须给 reason（不许无理由停）")
        if self.detail and not is_single_line(self.detail):
            problems.append("detail 必须单行")
        for label, values in (("directive", (self.directive,)), ("directives", self.directives)):
            for item in values:
                if not item:
                    continue
                if not isinstance(item, str) or not re.match(r"^[a-z][a-z0-9_]*$", item):
                    problems.append("%s 必须是小写 snake_case 动作名：%r" % (label, item))
            if len(set(values)) != len(values):
                problems.append("%s 有重复项" % label)
        if self.directive and self.directives and self.directive not in self.directives:
            problems.append(
                "directive=%r 不在 directives=%r 里（两个字段打架）"
                % (self.directive, list(self.directives))
            )
        if self.target_level and self.target_level not in CANDIDATE_LEVEL_VALUES:
            problems.append(
                "target_level 必须是 %s 之一：%r"
                % ("/".join(CANDIDATE_LEVEL_VALUES), self.target_level)
            )
        if self.target_language and not is_single_line(self.target_language):
            problems.append("target_language 必须单行")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_stop": self.should_stop,
            "reason": self.reason,
            "action": self.action,
            "detail": self.detail,
            "directive": self.directive,
            "directives": list(self.directives),
            "target_level": self.target_level,
            "target_language": self.target_language,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "StopState":
        where = "StopState"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            (),
            ("should_stop", "reason", "action", "detail", "directive", "directives",
             "target_level", "target_language"),
        )
        return cls(
            should_stop=as_bool(data.get("should_stop", False), where + ".should_stop"),
            reason=as_str(data.get("reason", "none"), where + ".reason"),
            action=as_str(data.get("action", "continue"), where + ".action"),
            detail=as_str(data.get("detail", ""), where + ".detail"),
            directive=as_str(data.get("directive", ""), where + ".directive"),
            directives=as_str_list(data.get("directives", []), where + ".directives"),
            target_level=as_str(data.get("target_level", ""), where + ".target_level"),
            target_language=as_str(
                data.get("target_language", ""), where + ".target_language"
            ),
        )


@dataclass(frozen=True)
class LedgerSummary:
    """账本摘要（P1-B 缺口 ``ledger_total`` + ``round_best``）。

    旧 brief / loop status 都渲染「账本 N 条 / M 轮 / 本轮最好」，但
    ``Blackboard.history`` 只承载最近 ``MAX_HISTORY`` 条 —— 冠军若在窗口外，
    「本轮最好」会显示 ``—``（moe 实测）。本结构把**全量**统计单独承载：

    - ``total``：有 tag 的测量记录条数（与 ``loop.py::_status_records`` 同契约）；
    - ``rounds``：与 ``loop.py::round_stats`` 同规则（同 key 首次出现算一轮）；
    - ``round_best_ms``：全账本 ``ACCEPTED*`` 的最小 ``cand_ms``（排除
      ``ACCEPTED_VS_TASK_BASELINE``，与 brief 的「本轮最好」同规则）——
      **和 ``best`` 口径不同**：best 取 knowledge/base/账本三源最小者，round_best
      只认账本，是「本轮证据」的冠军。
    """

    total: int = 0
    rounds: int = 0
    accepted: int = 0
    rejected: int = 0
    inconclusive: int = 0
    other: int = 0
    round_best_ms: float | None = None
    last_ts: str = ""
    path: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []
        counters = {
            "total": self.total,
            "rounds": self.rounds,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "inconclusive": self.inconclusive,
            "other": self.other,
        }
        for name, value in counters.items():
            if isinstance(value, bool) or not isinstance(value, int):
                problems.append("%s 必须是整数" % name)
            elif value < 0:
                problems.append("%s 不能为负" % name)
        if not any(isinstance(v, bool) or not isinstance(v, int) for v in counters.values()):
            if self.rounds > self.total:
                problems.append(
                    "rounds(%d) 不能大于 total(%d)（一轮至少一条记录）"
                    % (self.rounds, self.total)
                )
            counted = self.accepted + self.rejected + self.inconclusive + self.other
            if counted != self.total:
                problems.append(
                    "accepted+rejected+inconclusive+other=%d 必须等于 total=%d"
                    "（每条记录都要被归一类，不许静默丢）" % (counted, self.total)
                )
        if self.round_best_ms is not None:
            if isinstance(self.round_best_ms, bool) or not isinstance(
                self.round_best_ms, (int, float)
            ):
                problems.append("round_best_ms 必须是数字或 null")
            elif float(self.round_best_ms) <= 0:
                problems.append("round_best_ms 必须 > 0")
        if self.last_ts and not is_timestamp(self.last_ts):
            problems.append("last_ts 格式非法：%r" % (self.last_ts,))
        if self.path and not is_single_line(self.path):
            problems.append("path 必须单行")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "rounds": self.rounds,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "inconclusive": self.inconclusive,
            "other": self.other,
            "round_best_ms": self.round_best_ms,
            "last_ts": self.last_ts,
            "path": self.path,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "LedgerSummary":
        where = "LedgerSummary"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            (),
            ("total", "rounds", "accepted", "rejected", "inconclusive", "other",
             "round_best_ms", "last_ts", "path"),
        )

        def _opt_float(key: str) -> float | None:
            value = data.get(key)
            return None if value is None else as_float(value, where + "." + key)

        return cls(
            total=as_int(data.get("total", 0), where + ".total"),
            rounds=as_int(data.get("rounds", 0), where + ".rounds"),
            accepted=as_int(data.get("accepted", 0), where + ".accepted"),
            rejected=as_int(data.get("rejected", 0), where + ".rejected"),
            inconclusive=as_int(data.get("inconclusive", 0), where + ".inconclusive"),
            other=as_int(data.get("other", 0), where + ".other"),
            round_best_ms=_opt_float("round_best_ms"),
            last_ts=as_str(data.get("last_ts", ""), where + ".last_ts"),
            path=as_str(data.get("path", ""), where + ".path"),
        )


@dataclass(frozen=True)
class BudgetState:
    """预算余量（P1-B 缺口 ``budget``）。

    来源与 ``loop.py::_budget_line`` / ``_budget_from_records`` 同口径：
    ``OPBENCH_DEADLINE_TS``（绝对 unix 秒）优先；否则 ``OPBENCH_BUDGET_S`` +
    账本最近 ts 推算。**拿不到就 remain=None，不编**。
    """

    budget_s: int | None = None
    remain_s: int | None = None
    remain_ratio: float | None = None
    source: str = ""
    deadline_ts: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.budget_s is not None:
            if isinstance(self.budget_s, bool) or not isinstance(self.budget_s, int):
                problems.append("budget_s 必须是整数或 null")
            elif self.budget_s <= 0:
                problems.append("budget_s 必须 > 0")
        if self.remain_s is not None:
            if isinstance(self.remain_s, bool) or not isinstance(self.remain_s, int):
                problems.append("remain_s 必须是整数或 null")
            elif self.remain_s < 0:
                problems.append("remain_s 不能为负")
            if (
                self.budget_s is not None
                and isinstance(self.remain_s, int)
                and not isinstance(self.remain_s, bool)
                and self.remain_s > self.budget_s
            ):
                problems.append(
                    "remain_s(%d) 不能大于 budget_s(%d)" % (self.remain_s, self.budget_s)
                )
        if self.remain_ratio is not None:
            if isinstance(self.remain_ratio, bool) or not isinstance(
                self.remain_ratio, (int, float)
            ):
                problems.append("remain_ratio 必须是数字或 null")
            elif not (0.0 <= float(self.remain_ratio) <= 1.0):
                problems.append("remain_ratio 必须在 [0, 1]：%r" % (self.remain_ratio,))
        if self.source and not is_single_line(self.source):
            problems.append("source 必须单行")
        if self.deadline_ts and not is_timestamp(self.deadline_ts):
            problems.append("deadline_ts 格式非法：%r" % (self.deadline_ts,))
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_s": self.budget_s,
            "remain_s": self.remain_s,
            "remain_ratio": self.remain_ratio,
            "source": self.source,
            "deadline_ts": self.deadline_ts,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "BudgetState":
        where = "BudgetState"
        data = check_mapping(raw, where)
        expect_keys(
            data, where, (), ("budget_s", "remain_s", "remain_ratio", "source", "deadline_ts")
        )

        def _opt_int(key: str) -> int | None:
            value = data.get(key)
            return None if value is None else as_int(value, where + "." + key)

        def _opt_float(key: str) -> float | None:
            value = data.get(key)
            return None if value is None else as_float(value, where + "." + key)

        return cls(
            budget_s=_opt_int("budget_s"),
            remain_s=_opt_int("remain_s"),
            remain_ratio=_opt_float("remain_ratio"),
            source=as_str(data.get("source", ""), where + ".source"),
            deadline_ts=as_str(data.get("deadline_ts", ""), where + ".deadline_ts"),
        )


@dataclass(frozen=True)
class FreshnessState:
    """证据新鲜度（P1-B 缺口 ``evidence_freshness``）。

    判据**不在这里算**：``engine/perf_evidence.py`` 的 ``pmc_status/isa_status/
    trace_status`` 才是单一真源（它做源码指纹/mtime 对账）。本结构只承载结果：
    ``stale=True`` 表示产物早于被测源码（ISA/PMC 描述的是上一版实现）。
    """

    kind: ArtifactKind
    stale: bool = False
    why: str = ""
    record: str = ""
    n_records: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ArtifactKind):
            object.__setattr__(
                self, "kind", ArtifactKind.parse(self.kind, where="FreshnessState.kind")
            )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.kind, ArtifactKind):
            problems.append("kind 必须是 ArtifactKind")
        elif self.kind not in (ArtifactKind.PMC, ArtifactKind.ISA, ArtifactKind.TRACE):
            problems.append(
                "kind 必须是 pmc/isa/trace 之一（只有这三种有新鲜度判据）：%r"
                % getattr(self.kind, "value", self.kind)
            )
        if not isinstance(self.stale, bool):
            problems.append("stale 必须是布尔")
        if self.why and not is_single_line(self.why):
            problems.append("why 必须单行")
        if self.record and not is_single_line(self.record):
            problems.append("record 必须单行")
        if isinstance(self.n_records, bool) or not isinstance(self.n_records, int):
            problems.append("n_records 必须是整数")
        elif self.n_records < 0:
            problems.append("n_records 不能为负")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "stale": self.stale,
            "why": self.why,
            "record": self.record,
            "n_records": self.n_records,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "FreshnessState":
        where = "FreshnessState"
        data = check_mapping(raw, where)
        expect_keys(data, where, ("kind",), ("stale", "why", "record", "n_records"))
        return cls(
            kind=ArtifactKind.parse(data["kind"], where=where + ".kind"),
            stale=as_bool(data.get("stale", False), where + ".stale"),
            why=as_str(data.get("why", ""), where + ".why"),
            record=as_str(data.get("record", ""), where + ".record"),
            n_records=as_int(data.get("n_records", 0), where + ".n_records"),
        )


def _is_name(value: str) -> bool:
    return isinstance(value, str) and bool(re.match(_NAME_PATTERN, value))


# ---------------------------------------------------------------------------
# Blackboard
# ---------------------------------------------------------------------------


@dataclass
class Blackboard:
    """单一运行时状态。**可变**（引擎每步 commit 一次），但不允许绕过 validate 写盘。

    字段与设计文档 §5.1 一一对应；缺数据的字段用 ``None`` / 空列表，**不许编造**。

    P2-A 新增字段（全部带默认值，旧 JSON 兼容）：
    - ``ledger``：全量账本摘要（total/rounds/round_best），替代「history 只载最近 N 条」；
    - ``budget``：预算余量（``None`` = 没注入，不编）；
    - ``freshness``：PMC/ISA/TRACE 的新鲜度判定（判据来自 perf_evidence）；
    - ``stage_spec`` / ``stage_spec_source``：当前 stage 的契约（P2-B 注册表按 stage 注入）。
    """

    spec: CardSpec
    stage: StageId
    iteration: int = 0
    roofline: RooflineSnapshot | None = None
    evidence: dict[ArtifactKind, ArtifactRef] = field(default_factory=dict)
    candidates: list[CandidateState] = field(default_factory=list)
    history: list[TrialRef] = field(default_factory=list)
    best: BestKnown | None = None
    stop: StopState = field(default_factory=StopState)
    next_action: Action | None = None
    warnings: list[str] = field(default_factory=list)
    ledger: LedgerSummary = field(default_factory=LedgerSummary)
    budget: BudgetState | None = None
    freshness: dict[ArtifactKind, FreshnessState] = field(default_factory=dict)
    stage_spec: StageSpec | None = None
    stage_spec_source: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.spec, dict):
            self.spec = CardSpec.from_dict(self.spec)
        self.stage = StageId.parse(self.stage, where="Blackboard.stage")
        if isinstance(self.roofline, dict):
            self.roofline = RooflineSnapshot.from_dict(self.roofline)
        evidence: dict[ArtifactKind, ArtifactRef] = {}
        for key, value in dict(self.evidence or {}).items():
            kind = ArtifactKind.parse(key, where="Blackboard.evidence 键")
            ref = value if isinstance(value, ArtifactRef) else ArtifactRef.from_dict(value)
            evidence[kind] = ref
        self.evidence = evidence
        self.candidates = [
            item if isinstance(item, CandidateState) else CandidateState.from_dict(item)
            for item in (self.candidates or [])
        ]
        self.history = [
            item if isinstance(item, TrialRef) else TrialRef.from_dict(item)
            for item in (self.history or [])
        ]
        if isinstance(self.best, dict):
            self.best = BestKnown.from_dict(self.best)
        if isinstance(self.stop, dict):
            self.stop = StopState.from_dict(self.stop)
        elif self.stop is None:
            self.stop = StopState()
        if isinstance(self.next_action, dict):
            self.next_action = Action.from_dict(self.next_action)
        self.warnings = list(self.warnings or ())
        if isinstance(self.ledger, dict):
            self.ledger = LedgerSummary.from_dict(self.ledger)
        elif self.ledger is None:
            self.ledger = LedgerSummary()
        if isinstance(self.budget, dict):
            self.budget = BudgetState.from_dict(self.budget)
        freshness: dict[ArtifactKind, FreshnessState] = {}
        for key, value in dict(self.freshness or {}).items():
            kind = ArtifactKind.parse(key, where="Blackboard.freshness 键")
            state = (
                value if isinstance(value, FreshnessState) else FreshnessState.from_dict(value)
            )
            freshness[kind] = state
        self.freshness = freshness
        if isinstance(self.stage_spec, dict):
            self.stage_spec = StageSpec.from_dict(self.stage_spec)
        self.stage_spec_source = str(self.stage_spec_source or "")

    # -- 校验 ---------------------------------------------------------------

    def validate(self) -> list[str]:
        """返回问题清单；**空列表=合法**。不抛异常，一次报全。"""
        problems: list[str] = []
        if not isinstance(self.spec, CardSpec):
            problems.append("spec 必须是 CardSpec")
        else:
            problems.extend(_problems("spec", self.spec.validate()))

        if not isinstance(self.stage, StageId):
            problems.append("stage 必须是 StageId")

        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            problems.append("iteration 必须是整数")
        elif self.iteration < 0:
            problems.append("iteration 不能为负")

        if self.roofline is not None:
            if not isinstance(self.roofline, RooflineSnapshot):
                problems.append("roofline 必须是 RooflineSnapshot 或 null")
            else:
                problems.extend(_problems("roofline", self.roofline.validate()))

        evidence = self.evidence if isinstance(self.evidence, dict) else None
        if evidence is None:
            problems.append("evidence 必须是 dict[ArtifactKind, ArtifactRef]")
        else:
            for key, ref in evidence.items():
                label = "evidence[%s]" % getattr(key, "value", key)
                if not isinstance(key, ArtifactKind):
                    problems.append("%s 键必须是 ArtifactKind" % label)
                if not isinstance(ref, ArtifactRef):
                    problems.append("%s 值必须是 ArtifactRef" % label)
                    continue
                if isinstance(key, ArtifactKind) and ref.kind is not key:
                    problems.append(
                        "%s 的 kind 与键不一致（键=%s，ref.kind=%s）"
                        % (label, key.value, getattr(ref.kind, "value", ref.kind))
                    )
                problems.extend(_problems(label, ref.validate()))
                # 证据必须能追溯到源码/产物：没有 sha 的"证据"不算证据。
                if not ref.sha256:
                    problems.append("%s.sha256 为空（证据必须带指纹）" % label)
                if not ref.producer:
                    problems.append("%s.producer 为空（证据必须记产出工具）" % label)

        candidates = self.candidates if isinstance(self.candidates, list) else None
        if candidates is None:
            problems.append("candidates 必须是 list[CandidateState]")
        else:
            seen: set[str] = set()
            for index, item in enumerate(candidates):
                label = "candidates[%d]" % index
                if not isinstance(item, CandidateState):
                    problems.append("%s 必须是 CandidateState" % label)
                    continue
                problems.extend(_problems(label, item.validate()))
                if item.id in seen:
                    problems.append("%s.id 重复：%r" % (label, item.id))
                seen.add(item.id)

        history = self.history if isinstance(self.history, list) else None
        if history is None:
            problems.append("history 必须是 list[TrialRef]")
        else:
            for index, item in enumerate(history):
                label = "history[%d]" % index
                if not isinstance(item, TrialRef):
                    problems.append("%s 必须是 TrialRef" % label)
                    continue
                problems.extend(_problems(label, item.validate()))

        if self.best is not None:
            if not isinstance(self.best, BestKnown):
                problems.append("best 必须是 BestKnown 或 null")
            else:
                problems.extend(_problems("best", self.best.validate()))
                if (
                    isinstance(self.spec, CardSpec)
                    and self.spec.shapes
                    and self.best.shape
                    and self.best.shape not in self.spec.shapes
                ):
                    problems.append(
                        "best.shape=%r 不在 spec.shapes=%r 里"
                        % (self.best.shape, list(self.spec.shapes))
                    )

        if not isinstance(self.stop, StopState):
            problems.append("stop 必须是 StopState")
        else:
            problems.extend(_problems("stop", self.stop.validate()))

        if self.next_action is not None:
            if not isinstance(self.next_action, Action):
                problems.append("next_action 必须是 Action 或 null")
            else:
                problems.extend(_problems("next_action", self.next_action.validate()))
                if (
                    isinstance(self.stop, StopState)
                    and self.stop.should_stop
                    and self.next_action.kind not in (ActionKind.FINISH, ActionKind.BLOCKED)
                ):
                    problems.append(
                        "stop.should_stop=true 但 next_action.kind=%s（只允许 finish/blocked）"
                        % self.next_action.kind.value
                    )
                if (
                    isinstance(self.stop, StopState)
                    and not self.stop.should_stop
                    and self.next_action.kind in (ActionKind.FINISH, ActionKind.BLOCKED)
                ):
                    problems.append(
                        "next_action.kind=%s 但 stop.should_stop=false（停判与动作矛盾）"
                        % self.next_action.kind.value
                    )

        if not isinstance(self.ledger, LedgerSummary):
            problems.append("ledger 必须是 LedgerSummary")
        else:
            problems.extend(_problems("ledger", self.ledger.validate()))

        if self.budget is not None:
            if not isinstance(self.budget, BudgetState):
                problems.append("budget 必须是 BudgetState 或 null")
            else:
                problems.extend(_problems("budget", self.budget.validate()))

        freshness = self.freshness if isinstance(self.freshness, dict) else None
        if freshness is None:
            problems.append("freshness 必须是 dict[ArtifactKind, FreshnessState]")
        else:
            for key, state in freshness.items():
                label = "freshness[%s]" % getattr(key, "value", key)
                if not isinstance(key, ArtifactKind):
                    problems.append("%s 键必须是 ArtifactKind" % label)
                if not isinstance(state, FreshnessState):
                    problems.append("%s 值必须是 FreshnessState" % label)
                    continue
                if isinstance(key, ArtifactKind) and state.kind is not key:
                    problems.append(
                        "%s 的 kind 与键不一致（键=%s，state.kind=%s）"
                        % (label, key.value, getattr(state.kind, "value", state.kind))
                    )
                problems.extend(_problems(label, state.validate()))

        if self.stage_spec is not None:
            if not isinstance(self.stage_spec, StageSpec):
                problems.append("stage_spec 必须是 StageSpec 或 null")
            else:
                problems.extend(_problems("stage_spec", self.stage_spec.validate()))
                if (
                    isinstance(self.stage, StageId)
                    and isinstance(self.stage_spec.id, StageId)
                    and self.stage_spec.id is not self.stage
                ):
                    problems.append(
                        "stage_spec.id=%s 与 blackboard.stage=%s 不一致"
                        % (self.stage_spec.id.value, self.stage.value)
                    )
        if self.stage_spec_source and not is_single_line(self.stage_spec_source):
            problems.append("stage_spec_source 必须单行")
        elif self.stage_spec_source and not isinstance(self.stage_spec_source, str):
            problems.append("stage_spec_source 必须是字符串")

        if not isinstance(self.warnings, list):
            problems.append("warnings 必须是 list[str]")
        else:
            for index, warning in enumerate(self.warnings):
                label = "warnings[%d]" % index
                if not is_filled(warning):
                    problems.append("%s 不能为空字符串" % label)
                elif not is_single_line(warning):
                    problems.append("%s 必须单行（要进 ≤60 行上下文）" % label)
        return problems

    def raise_if_invalid(self) -> None:
        problems = self.validate()
        if problems:
            raise ContractError("Blackboard 校验失败（%d 项）：\n- %s" % (len(problems), "\n- ".join(problems)))

    # -- 序列化 -------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "kind": "blackboard",
            "spec": self.spec.to_dict(),
            "stage": self.stage.value,
            "iteration": self.iteration,
            "roofline": None if self.roofline is None else self.roofline.to_dict(),
            "evidence": {
                kind.value: ref.to_dict()
                for kind, ref in self.evidence.items()
            },
            "candidates": [item.to_dict() for item in self.candidates],
            "history": [item.to_dict() for item in self.history],
            "best": None if self.best is None else self.best.to_dict(),
            "stop": self.stop.to_dict(),
            "next_action": None if self.next_action is None else self.next_action.to_dict(),
            "warnings": list(self.warnings),
            "ledger": self.ledger.to_dict(),
            "budget": None if self.budget is None else self.budget.to_dict(),
            "freshness": {
                kind.value: state.to_dict() for kind, state in self.freshness.items()
            },
            "stage_spec": None if self.stage_spec is None else self.stage_spec.to_dict(),
            "stage_spec_source": self.stage_spec_source,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Blackboard":
        where = "Blackboard"
        data = check_mapping(raw, where)
        expect_keys(
            data,
            where,
            ("spec", "stage"),
            (
                "schema",
                "kind",
                "iteration",
                "roofline",
                "evidence",
                "candidates",
                "history",
                "best",
                "stop",
                "next_action",
                "warnings",
                "ledger",
                "budget",
                "freshness",
                "stage_spec",
                "stage_spec_source",
            ),
        )
        kind = data.get("kind", "blackboard")
        if kind != "blackboard":
            raise contract_fail(where + ".kind", "期望 'blackboard'，实际 %r" % (kind,))
        schema = as_int(data.get("schema", SCHEMA_VERSION), where + ".schema")
        if schema != SCHEMA_VERSION:
            raise contract_fail(
                where + ".schema", "不支持的 schema 版本 %r（本仓支持 %d）" % (schema, SCHEMA_VERSION)
            )
        evidence_raw = check_mapping(data.get("evidence", {}), where + ".evidence")
        evidence: dict[ArtifactKind, ArtifactRef] = {}
        for key, value in evidence_raw.items():
            kind = ArtifactKind.parse(key, where=where + ".evidence 键")
            evidence[kind] = ArtifactRef.from_dict(value)
        freshness_raw = check_mapping(data.get("freshness", {}), where + ".freshness")
        freshness: dict[ArtifactKind, FreshnessState] = {}
        for key, value in freshness_raw.items():
            kind = ArtifactKind.parse(key, where=where + ".freshness 键")
            freshness[kind] = FreshnessState.from_dict(value)
        roofline_raw = data.get("roofline")
        best_raw = data.get("best")
        stop_raw = data.get("stop")
        action_raw = data.get("next_action")
        budget_raw = data.get("budget")
        stage_spec_raw = data.get("stage_spec")
        ledger_raw = data.get("ledger")
        return cls(
            spec=CardSpec.from_dict(data["spec"]),
            stage=StageId.parse(data["stage"], where=where + ".stage"),
            iteration=as_int(data.get("iteration", 0), where + ".iteration"),
            roofline=None if roofline_raw is None else RooflineSnapshot.from_dict(roofline_raw),
            evidence=evidence,
            candidates=[
                CandidateState.from_dict(item)
                for item in _as_list(data.get("candidates", []), where + ".candidates")
            ],
            history=[
                TrialRef.from_dict(item)
                for item in _as_list(data.get("history", []), where + ".history")
            ],
            best=None if best_raw is None else BestKnown.from_dict(best_raw),
            stop=None if stop_raw is None else StopState.from_dict(stop_raw),
            next_action=None if action_raw is None else Action.from_dict(action_raw),
            warnings=list(as_str_list(data.get("warnings", []), where + ".warnings")),
            ledger=LedgerSummary() if ledger_raw is None else LedgerSummary.from_dict(ledger_raw),
            budget=None if budget_raw is None else BudgetState.from_dict(budget_raw),
            freshness=freshness,
            stage_spec=None if stage_spec_raw is None else StageSpec.from_dict(stage_spec_raw),
            stage_spec_source=as_str(
                data.get("stage_spec_source", ""), where + ".stage_spec_source"
            ),
        )

    # -- 渲染（纯函数） -----------------------------------------------------

    def render(self, view: Any, *, stage_spec: StageSpec | None = None) -> str:
        """渲染一种视图；见模块级 ``render``。"""
        return render(self, view, stage_spec=stage_spec)


# ---------------------------------------------------------------------------
# 行数控制
# ---------------------------------------------------------------------------


def clip_lines(lines: Iterable[str], limit: int, *, marker: str = "…（已截断）") -> list[str]:
    """行数硬截断：保留前 ``limit-1`` 行 + 一行截断标记（保证 ≤limit）。

    渲染器**必须**用它收口，否则「≤60 行」只是口号。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit 必须是正整数：%r" % (limit,))
    out = list(lines)
    if len(out) <= limit:
        return out
    dropped = len(out) - (limit - 1)
    return out[: limit - 1] + ["%s（%d 行）" % (marker, dropped)]


def _finish(view: str, lines: list[str]) -> str:
    return "\n".join(clip_lines(lines, VIEW_LINE_LIMITS[view]))


# ---------------------------------------------------------------------------
# 渲染公共片段
# ---------------------------------------------------------------------------


def _shapes(bb: Blackboard) -> str:
    return "、".join(bb.spec.shapes) if bb.spec.shapes else "—"


def _best_line(bb: Blackboard) -> str:
    best = bb.best
    if best is None:
        return "—（尚无冠军）"
    text = "%s %s @ %s · %d iters（%s）" % (
        best.tag,
        _fmt_ms(best.ms),
        best.shape,
        best.iters,
        best.source,
    )
    if best.runnable is False:
        text += " · ⚠️ 当前不可运行（不在 _common.py::VARIANTS）"
    return text


def _best_short(bb: Blackboard) -> str:
    best = bb.best
    if best is None:
        return "—"
    return "%s %s" % (best.tag, _fmt_ms(best.ms))


def _ratio(bb: Blackboard) -> str:
    roof = bb.roofline
    if roof is None or roof.achieved_tf is None or roof.achievable_tf is None:
        return "—"
    if roof.achievable_tf <= 0:
        return "—"
    return _fmt_pct(roof.achieved_tf / roof.achievable_tf)


def _roofline_line(bb: Blackboard) -> str:
    roof = bb.roofline
    if roof is None:
        return "—（还没做 Profile）"
    parts = ["binding=%s" % roof.binding]
    if roof.achieved_tf is not None and roof.achievable_tf is not None:
        parts.append(
            "achieved=%s / achievable=%s TF"
            % (_fmt_tf(roof.achieved_tf), _fmt_tf(roof.achievable_tf))
        )
    else:
        parts.append("achieved=— / achievable=—（分母 unknown，不许 fallback）")
    parts.append("达成率=%s" % _ratio(bb))
    parts.append("分母=%s" % roof.denominator_policy)
    if roof.measured_ms is not None:
        parts.append("实测=%s（%s）" % (_fmt_ms(roof.measured_ms), _fmt_us(roof.measured_ms)))
    return " · ".join(parts)


def _fmt_tf(value: float) -> str:
    return ("%.2f" % float(value)).rstrip("0").rstrip(".")


def _evidence_tokens(bb: Blackboard, kinds: Iterable[ArtifactKind] | None = None) -> str:
    evidence = bb.evidence
    selected = list(kinds) if kinds is not None else [ArtifactKind.PMC, ArtifactKind.ISA, ArtifactKind.TRACE]
    tokens = []
    for kind in selected:
        tokens.append("%s%s" % (kind.value, "✓" if kind in evidence else "—"))
    return " ".join(tokens)


def _evidence_detail(bb: Blackboard) -> list[str]:
    if not bb.evidence:
        return ["- 证据      —（本轮还没采）"]
    lines = []
    for kind in (ArtifactKind.PMC, ArtifactKind.ISA, ArtifactKind.TRACE):
        ref = bb.evidence.get(kind)
        if ref is None:
            lines.append("- %-8s  —" % kind.value)
            continue
        lines.append(
            "- %-8s  %s · %s · ts=%s · producer=%s"
            % (kind.value, _short_sha(ref.sha256), ref.path, _dash(ref.ts), _dash(ref.producer))
        )
    for kind, ref in bb.evidence.items():
        if kind in (ArtifactKind.PMC, ArtifactKind.ISA, ArtifactKind.TRACE):
            continue
        lines.append("- %-8s  %s · %s" % (kind.value, _short_sha(ref.sha256), ref.path))
    return lines


def _candidate_counts(bb: Blackboard) -> str:
    if not bb.candidates:
        return "0 条"
    counts: dict[str, int] = {}
    for item in bb.candidates:
        counts[item.status] = counts.get(item.status, 0) + 1
    detail = " ".join(
        "%s=%d" % (status, counts[status])
        for status in CANDIDATE_STATUSES
        if status in counts
    )
    return "%d 条（%s）%s%s" % (
        len(bb.candidates),
        detail,
        _candidate_level_note(bb),
        _refutes_note(bb),
    )


def _refuted_directions(bb: Blackboard) -> str:
    dead = [item for item in bb.candidates if item.status in ("refuted", "dead")]
    # 去重保序（同一方向可能有多条候选）
    seen: set[str] = set()
    unique = []
    for item in dead:
        if item.direction in seen:
            continue
        seen.add(item.direction)
        unique.append(item)
    if not unique:
        return "—"
    rendered = []
    for item in unique:
        if item.refutes > 0:
            rendered.append("%s（refutes=%d）" % (item.direction, item.refutes))
        else:
            rendered.append(item.direction)
    return "、".join(rendered)


def _history_lines(bb: Blackboard, limit: int = 3) -> list[str]:
    if not bb.history:
        return ["- 最近 trial  —（本轮还没有记录）"]
    recent = bb.history[-limit:]
    lines = []
    for trial in recent:
        bits = [trial.tag, trial.decision]
        if trial.delta_ratio is not None:
            bits.append("%+.1f%%" % (trial.delta_ratio * 100.0))
        if trial.cand_ms is not None:
            bits.append(_fmt_ms(trial.cand_ms))
        if trial.shape:
            bits.append(trial.shape)
        lines.append("- " + " · ".join(bits))
    return lines


def _accepted_best_ms(bb: Blackboard) -> float | None:
    values = [
        item.cand_ms
        for item in bb.history
        if item.decision == "ACCEPTED" and item.cand_ms is not None
    ]
    return min(values) if values else None


def _round_best_ms(bb: Blackboard) -> float | None:
    """「本轮最好」= 全账本 ACCEPTED 最小值（``ledger.round_best_ms``）优先。

    P1-B 缺口 ``round_best``：``history`` 只载最近 N 条，冠军在窗口外时旧渲染
    只剩 ``—``；``ledger.round_best_ms`` 由全量账本算出（与 best 同源不同口径）。
    没有 ledger 摘要（v0 黑板/旧 JSON）时退回 history 窗口内最小值。
    """
    if isinstance(bb.ledger, LedgerSummary) and bb.ledger.round_best_ms is not None:
        return bb.ledger.round_best_ms
    return _accepted_best_ms(bb)


def _fmt_budget(budget: "BudgetState") -> str:
    """预算一行的值部分（**只在 budget 不是 None 时调用**，保持旧快照不变）。"""
    if budget.remain_s is None:
        source = budget.source or "未注入"
        return "—（无 deadline；来源=%s）" % source
    minutes, seconds = divmod(int(budget.remain_s), 60)
    text = "剩 %d 分 %02d 秒" % (minutes, seconds)
    if budget.remain_ratio is not None:
        text += "（%.0f%%）" % (budget.remain_ratio * 100.0)
    if budget.source:
        text += " · 来源=%s" % budget.source
    if budget.remain_s < 180:
        text += "  ← 先写 report.md / 落交付物，别再开新一轮"
    return text


def _ledger_line(bb: Blackboard, *, bullet: str = "- ") -> list[str]:
    """账本摘要行（P1-B 缺口 ``ledger_total``）。空账本不渲染（保持旧快照）。"""
    ledger = bb.ledger
    if not isinstance(ledger, LedgerSummary) or ledger.total <= 0:
        return []
    bits = ["%d 条 / %d 轮" % (ledger.total, ledger.rounds)]
    if ledger.accepted:
        bits.append("ACCEPTED %d" % ledger.accepted)
    if ledger.rejected:
        bits.append("REJECTED %d" % ledger.rejected)
    if ledger.inconclusive:
        bits.append("INCONCLUSIVE %d" % ledger.inconclusive)
    if ledger.other:
        bits.append("其它 %d" % ledger.other)
    if ledger.last_ts:
        bits.append("最近 %s" % ledger.last_ts)
    if ledger.round_best_ms is not None:
        bits.append("本轮最好 %s" % _fmt_ms(ledger.round_best_ms))
    return ["%s账本      %s" % (bullet, " · ".join(bits))]


def _freshness_line(bb: Blackboard, *, bullet: str = "- ") -> list[str]:
    """证据新鲜度行（P1-B 缺口 ``evidence_freshness``）。没有判据就不渲染。"""
    if not bb.freshness:
        return []
    tokens = []
    for kind in (ArtifactKind.PMC, ArtifactKind.ISA, ArtifactKind.TRACE):
        state = bb.freshness.get(kind)
        if state is None:
            continue
        if state.stale:
            why = state.why[:36] + "…" if len(state.why) > 36 else state.why
            tokens.append("%s✗（过期：%s）" % (kind.value, why or "源码已改"))
        else:
            tokens.append("%s✓" % kind.value)
    if not tokens:
        return []
    return ["%s新鲜度    %s" % (bullet, " ".join(tokens))]


def _candidate_level_note(bb: Blackboard) -> str:
    """候选里 level=unknown 的计数（P1-B 缺口「候选 level 兼容」的可见提示）。"""
    unknown = [item.id for item in bb.candidates if not item.level_known]
    if not unknown:
        return ""
    return " · level=unknown×%d" % len(unknown)


def _refutes_note(bb: Blackboard) -> str:
    """候选 refutes 合计（P1-B 缺口 ``refutes`` 的可见提示）。"""
    total = sum(item.refutes for item in bb.candidates)
    return " · refutes=%d" % total if total else ""


def _available_artifacts(bb: Blackboard) -> set[ArtifactKind]:
    available = set(bb.evidence.keys())
    if bb.spec is not None:
        available.add(ArtifactKind.SPEC)
    if bb.roofline is not None:
        available.add(ArtifactKind.ROOFLINE_SNAPSHOT)
    return available


def _requires_line(bb: Blackboard, spec: StageSpec | None) -> list[str]:
    if spec is None:
        return ["- 入口 artifact  —（未提供 StageSpec：P1 接入 registry 后渲染）"]
    available = _available_artifacts(bb)
    requires = list(spec.requires)
    missing = [kind.value for kind in requires if kind not in available]
    ready = len(requires) - len(missing)
    text = "、".join(kind.value for kind in requires) if requires else "—"
    suffix = "（已备 %d/%d；缺 %s）" % (ready, len(requires), "、".join(missing)) if missing else "（齐）"
    return ["- 入口 artifact  %s%s" % (text, suffix)]


def _stage_contract_lines(bb: Blackboard, spec: StageSpec | None) -> list[str]:
    if spec is None:
        return [
            "- 入口 artifact  —（未提供 StageSpec：P1 接入 registry 后渲染）",
            "- 工具          —",
            "- 出口 artifact  —",
            "- 出口门        —",
            "- 模板          —",
        ]
    lines = list(_requires_line(bb, spec))
    lines.append("- 工具          %s" % ("、".join(spec.tools) if spec.tools else "—"))
    lines.append(
        "- 出口 artifact  %s" % ("、".join(kind.value for kind in spec.produces) or "—")
    )
    lines.append("- 出口门        %s" % spec.gate)
    lines.append("- 模板          %s" % spec.prompt_template)
    fallback = spec.fallback
    goto = fallback.goto.value if fallback.goto is not None else "—"
    lines.append(
        "- 失败回退      retry_max=%d · goto=%s · 记 refute=%s"
        % (fallback.retry_max, goto, "是" if fallback.mark_refuted else "否")
    )
    return lines


def _action_lines(bb: Blackboard, *, bullet: str = "- ") -> list[str]:
    """next_action 的几行。status 视图用 ``bullet=""`` 保持单屏标签对齐。"""
    action = bb.next_action
    if action is None:
        return ["%s下一步    —（引擎还没给 next_action）" % bullet]
    lines = ["%s下一步    %s —— %s" % (bullet, action.kind.value, action.reason)]
    if action.tool:
        lines.append("%s工具      %s" % (bullet, action.tool))
    if action.command:
        lines.append("%s命令      %s" % (bullet, action.command))
    if action.payload:
        compact = ", ".join(
            "%s=%s" % (key, _dash(value)) for key, value in action.payload.items()
        )
        lines.append("%s参数      %s" % (bullet, compact))
    return lines


def _stop_lines(bb: Blackboard) -> list[str]:
    stop = bb.stop
    state = "停止" if stop.should_stop else "继续"
    lines = [
        "- 停止判据  %s（reason=%s，action=%s）" % (state, stop.reason, stop.action)
    ]
    if stop.detail:
        lines.append("- 判据说明  %s" % stop.detail)
    if stop.directive or stop.directives:
        directives = "、".join(stop.directives) if stop.directives else stop.directive
        target = []
        if stop.target_level:
            target.append("目标层=%s" % stop.target_level)
        if stop.target_language:
            target.append("目标语言=%s" % stop.target_language)
        suffix = "（%s）" % " · ".join(target) if target else ""
        lines.append("- 判据动作  %s%s" % (directives, suffix))
    # 预算行：``budget=None`` 时保持 P0-D 的旧文案（快照测试锁的就是这条），
    # 有 BudgetState 才渲染真实余量（P1-B 缺口 ``budget``）。
    if bb.budget is None:
        lines.append("- 预算      —（v0 不在 blackboard；由 harness 环境提供）")
    else:
        lines.append("- 预算      %s" % _fmt_budget(bb.budget))
    return lines


# ---------------------------------------------------------------------------
# 三种视图
# ---------------------------------------------------------------------------


def _render_brief(bb: Blackboard) -> list[str]:
    lines: list[str] = []
    lines.append("# 简报 · %s · %s · 第 %d 轮" % (bb.spec.card, bb.stage.value, bb.iteration))
    lines.append("")

    lines.append("## 1. 目标")
    lines.append("- 卡        %s" % bb.spec.card)
    lines.append("- 形状      %s" % _shapes(bb))
    lines.append("- 卡面指纹  %s" % _short_sha(bb.spec.sha256))
    lines.append("")

    lines.append("## 2. 当前最好")
    lines.append("- 冠军      %s" % _best_line(bb))
    accepted = _round_best_ms(bb)
    lines.append("- 本轮最好  %s" % ("—" if accepted is None else _fmt_ms(accepted)))
    lines.append("")

    lines.append("## 3. 瓶颈画像")
    lines.append("- 读数      %s" % _roofline_line(bb))
    lines.append("")

    lines.append("## 4. 证据")
    lines.append("- 概览      %s（%d 条）" % (_evidence_tokens(bb), len(bb.evidence)))
    lines.extend(_evidence_detail(bb))
    lines.extend(_freshness_line(bb))
    lines.append("")

    lines.append("## 5. 候选与历史")
    lines.append("- 候选      %s" % _candidate_counts(bb))
    lines.extend(_ledger_line(bb))
    lines.extend(_history_lines(bb))
    lines.append("- 已封方向  %s" % _refuted_directions(bb))
    lines.append("")

    lines.append("## 6. 下一步")
    lines.extend(_action_lines(bb))
    lines.extend(_stop_lines(bb))
    lines.append("")

    lines.append("## 7. 警告")
    if bb.warnings:
        lines.extend("- " + warning for warning in bb.warnings)
    else:
        lines.append("- 无")
    return lines


def _render_status(bb: Blackboard) -> list[str]:
    lines: list[str] = []
    lines.append("卡片      %s" % bb.spec.card)
    lines.append("阶段      %s（第 %d 轮）" % (bb.stage.value, bb.iteration))
    lines.append("最好      %s" % _best_short(bb))
    lines.append("瓶颈      %s" % _roofline_line(bb))
    lines.append("证据      %s（%d 条）" % (_evidence_tokens(bb), len(bb.evidence)))
    lines.extend(_freshness_line(bb, bullet=""))
    lines.append("候选      %s" % _candidate_counts(bb))
    lines.extend(_ledger_line(bb, bullet=""))
    history = bb.history[-3:]
    if history:
        summary = "；".join(
            "%s %s%s"
            % (item.tag, item.decision, "" if item.delta_ratio is None else " %+.1f%%" % (item.delta_ratio * 100.0))
            for item in history
        )
    else:
        summary = "—"
    lines.append("历史      %s" % summary)
    stop = bb.stop
    lines.append("停止      %s（reason=%s）" % ("停止" if stop.should_stop else "继续", stop.reason))
    if bb.budget is not None:
        lines.append("预算      %s" % _fmt_budget(bb.budget))
    lines.extend(_action_lines(bb, bullet=""))
    if bb.warnings:
        lines.append("警告      %s（共 %d 条）" % (bb.warnings[0], len(bb.warnings)))
    else:
        lines.append("警告      无")
    return lines


def _render_stage(bb: Blackboard, stage_spec: StageSpec | None) -> list[str]:
    # P2-B：调用方没显式传 StageSpec 时用 Blackboard 自带的（registry 注入）。
    if stage_spec is None:
        stage_spec = bb.stage_spec
    lines: list[str] = []
    lines.append(
        "# Stage %s · %s · 第 %d 轮" % (bb.stage.short, bb.spec.card, bb.iteration)
    )
    lines.append("")

    lines.append("## 1. 目标")
    lines.append("- 卡/形状    %s · %s" % (bb.spec.card, _shapes(bb)))
    lines.append("- 必须超过   %s" % _best_short(bb))
    if stage_spec is not None:
        lines.append("- 阶段职责   %s" % stage_spec.purpose)
    lines.append("")

    lines.append("## 2. 当前最好")
    lines.append("- 冠军       %s" % _best_line(bb))
    accepted = _round_best_ms(bb)
    lines.append("- 本轮最好   %s" % ("—" if accepted is None else _fmt_ms(accepted)))
    lines.append("")

    lines.append("## 3. 瓶颈画像")
    lines.append("- 读数       %s" % _roofline_line(bb))
    roofline_sha = (
        "—"
        if bb.roofline is None or bb.roofline.artifact is None
        else _short_sha(bb.roofline.artifact.sha256)
    )
    lines.append(
        "- 证据       %s · roofline@%s · 共 %d 条"
        % (_evidence_tokens(bb), roofline_sha, len(bb.evidence))
    )
    lines.extend(_freshness_line(bb))
    if stage_spec is not None and bb.stage_spec_source:
        lines.append("- 契约来源   %s" % bb.stage_spec_source)
    lines.append("")

    lines.append("## 4. 本 stage 必需")
    lines.extend(_stage_contract_lines(bb, stage_spec))
    lines.append("")

    lines.append("## 5. 历史摘要")
    lines.append("- 候选       %s" % _candidate_counts(bb))
    lines.extend(_ledger_line(bb))
    lines.extend(_history_lines(bb))
    lines.append("- 已封方向   %s" % _refuted_directions(bb))
    lines.append("")

    lines.append("## 6. 预算与停止")
    lines.extend(_stop_lines(bb))
    lines.extend(_action_lines(bb))

    if bb.warnings:
        lines.append("")
        lines.append("## 警告")
        lines.extend("- " + warning for warning in bb.warnings[:3])
        if len(bb.warnings) > 3:
            lines.append("- …（另有 %d 条，见 brief）" % (len(bb.warnings) - 3))
    return lines


def render(bb: Blackboard, view: Any, *, stage_spec: StageSpec | None = None) -> str:
    """把 Blackboard 渲染成文本（**纯函数**：不读磁盘、不 print、不改入参）。

    :param bb: 唯一状态来源。
    :param view: ``brief`` / ``status`` / ``stage``（大小写与枚举都可）。
    :param stage_spec: 仅 ``stage`` 视图使用；缺省时该块渲染 ``—``（不读 registry）。
    :return: 文本，行数 ≤ ``VIEW_LINE_LIMITS[view]``（stage 恒 ≤60）。
    :raises ValueError: view 非法。
    """
    if not isinstance(bb, Blackboard):
        raise TypeError("render 需要 Blackboard，实际 %s" % type(bb).__name__)
    parsed = BlackboardView.parse(view, where="render(view)")
    if parsed is BlackboardView.BRIEF:
        lines = _render_brief(bb)
    elif parsed is BlackboardView.STATUS:
        lines = _render_status(bb)
    else:
        lines = _render_stage(bb, stage_spec)
    return _finish(parsed.value, lines)
