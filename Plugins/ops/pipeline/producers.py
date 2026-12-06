#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产物生产者注册表（FIX4 P0-1：tools.collects ↔ TaskSpec.upstream 闭合）。

## 这个模块解决什么（R1 P0-1 / P0-3 / T4）

R1 实测：真实三卡（379/24/23 条账本）在 ``decision.signature`` 里
``has_impl`` 恒 False ⇒ 恒触发 ``state.records_without_impl`` ⇒ **三卡恒 blocked**；
``card`` 任务又因 ``upstream=(SPEC,)`` 在 ``has_spec=false`` 时自锁。根因是
**design §11 的接线清单没有「谁生产 evidence」这一步**：

- ``tools/registry.py`` 的 ``ToolSpec.collects`` 只说明「工具收哪种产物」，
  并不说明「这种产物由谁落盘、落在哪、怎么进 Blackboard」；
- SPEC（题面 definition.json / task.md）是**外部输入**，不是本会话产物；
- IMPL_CODE/BUILD 由 agent 写代码产生（引擎 persist 落进 variants/bench_std），
  也没有声明。

本模块把每个 :class:`ArtifactKind` 的生产者钉死成四类之一：

================  =====================================================
kind              谁产出（落点）
================  =====================================================
``tool``          ``tools/registry.py`` 里 ``collects=<kind>`` 的工具
``agent``         agent 在 task 里直接写（implement/direction/sediment）
``engine``        引擎脚本落盘（loop.py run / persist / verify）
``external``      **外部输入**：题面/卡外文件（S0 之前就存在）
================  =====================================================

两条硬约束：

1. **每个 ArtifactKind 必须登记 ≥1 个生产者**（``validate()`` 全量检查；T4）；
   tool 类生产者的 id 由 ``test_evidence_producers`` 与 ``tools/registry.py`` 对账。
2. ``external`` 的产物**不要求本会话产出**：``decision.next_task`` /
   ``executor.plan_execution`` 的 upstream 校验对它们放行 —— 这是修
   「card 自锁」的判据（SPEC 来自题面/definition.json，card 任务就是去补它）。
   但 external 只是「入口即得」，不是「已有证据」：签名里的 has_* 仍按事实算。

为什么要「派生」：真实卡里 IMPL_CODE/BENCH 的持久化落点已经存在，只是从没进过
Blackboard（``results/bench_std.json::impl_verified.path`` / ``variants/*.json::
impl_path``）。``shadow._evidence`` 按本表的 ``derive`` 字段派生 —— 不新增
落盘格式、不碰卡数据，只把已有产物映射成 :class:`ArtifactRef`。
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from . import contracts as C
from . import rules

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

__all__ = [
    "ProducerKind",
    "Producer",
    "PRODUCERS",
    "EXTERNAL_INPUTS",
    "ARTIFACT_PREDICATE",
    "UPSTREAM_HOW",
    "producers_for",
    "is_external",
    "tool_ids",
    "predicate_for",
    "upstream_problem",
    "validate",
]


class ProducerKind(str, Enum):
    """生产者类别（只增不改：报告/测试按它统计）。"""

    TOOL = "tool"          # tools/registry.py 里 collects=<kind> 的工具
    AGENT = "agent"        # agent 在 task 里直接写（代码/方案/知识）
    ENGINE = "engine"      # 引擎/脚本落盘（账本/收据/裁决）
    EXTERNAL = "external"  # 外部输入（题面/卡外文件；S0 前即存在）


@dataclass(frozen=True)
class Producer:
    """一条生产者声明。

    :param kind: 生产者类别；
    :param ref: tool=工具 id / agent=task_type / engine=脚本名 / external=来源描述；
    :param landing: 落盘位置（仓库/卡相对路径模板；``{card}`` 由调用方换卡路径）；
    :param derive: 派生判据（``shadow._evidence`` 按这个把已有产物变成 ArtifactRef）；
    """

    kind: ProducerKind
    ref: str
    landing: str = ""
    derive: str = ""


def _tool(tool_id: str, landing: str = "", derive: str = "") -> Producer:
    return Producer(ProducerKind.TOOL, tool_id, landing, derive)


def _agent(task_type: str, landing: str = "") -> Producer:
    return Producer(ProducerKind.AGENT, task_type, landing)


def _engine(script: str, landing: str = "", derive: str = "") -> Producer:
    return Producer(ProducerKind.ENGINE, script, landing, derive)


def _external(source: str) -> Producer:
    return Producer(ProducerKind.EXTERNAL, source)


#: **唯一**生产者表（键 = ArtifactKind 全集；T4 断言无遗漏/无未知）。
#:
#: 派生判据命名约定（shadow 读取）：
#:   · ``bench_std.impl_verified`` —— results/bench_std.json 的 impl_verified.path；
#:   · ``variants.impl_path``      —— variants/*.json 的 impl_path；
#:   · ``bench_std``               —— results/bench_std.json 本体；
#:   · ``runs.receipts`` / ``runs.isa`` / ``runs.pmc`` / ``runs.kernel-trace``
#:     / ``runs.ablate`` / ``runs/diagnosis`` / ``runs/closed_loop`` /
#:     ``baselines.base`` —— shadow 已实现的既有派生。
PRODUCERS: dict[C.ArtifactKind, tuple[Producer, ...]] = {
    # ── 卡面 / 基线 ──────────────────────────────────────────────────────
    C.ArtifactKind.SPEC: (
        _external("题面 definition.json / workload.jsonl / task.md（S0 之前就存在）"),
        _agent("card", "Plugins/ops/skills/<card>/{contract,shapes,candidates}.yaml"),
    ),
    C.ArtifactKind.BASELINE_RECEIPT: (
        _engine("persist", "runs/persist + baselines/base.json", "baselines.base"),
    ),
    # ── 画像 / 证据采集（S1） ────────────────────────────────────────────
    C.ArtifactKind.ROOFLINE_SNAPSHOT: (
        _agent("analyze", "{card}/roofline.json"),
    ),
    C.ArtifactKind.PMC: (_tool("pmc_counters", "runs/pmc/*.json", "runs.pmc"),),
    C.ArtifactKind.ISA: (_tool("isa_probe", "runs/isa/*.ISA", "runs.isa"),),
    C.ArtifactKind.TRACE: (_tool("kernel_trace", "runs/kernel-trace/*.json", "runs.kernel-trace"),),
    C.ArtifactKind.ATT: (_tool("att_trace", "runs/att/*.json", "runs.att"),),
    C.ArtifactKind.STACK: (_tool("kernel_stack", "runs/stack/*.json", "runs.stack"),),
    # ── 方案 / 路线 / 计划（S2–S3） ────────────────────────────────────
    C.ArtifactKind.DESIGN: (_tool("design_space", "candidates.yaml / design 记录", ""),),
    C.ArtifactKind.CALIB: (_tool("measure_mode", "runs 口径记录", ""),),
    C.ArtifactKind.ROUTE_DECISION: (_agent("direction", "candidates.yaml 的 directions/candidates"),),
    C.ArtifactKind.PLAN: (
        _tool("derive_hip_plan", "runs/hip-plan/*.json", "runs.hip-plan"),
        _agent("implement", "卡内 kernels/ 方案（plan+实现同一步，设计 §4.2 第 6 行）"),
    ),
    # ── 实现 / 构建（S4） ────────────────────────────────────────────────
    C.ArtifactKind.IMPL_CODE: (
        _agent("implement", "{card}/variants/*.json + {card}/baselines/impl*.py"),
        _external("卡内既有实现（variants/*.json::impl_path / results/bench_std.json::impl_verified.path）"),
    ),
    C.ArtifactKind.BUILD: (_agent("implement", "{card}/kernels/build.sh + 构建日志"),),
    # ISA_SIDECAR 是 record_isa 落盘的「反汇编 + 源码 sha」sidecar（registry 的
    # isa_probe 只 collects=isa；sidecar 由引擎写 runs/isa，故归 engine 类）。
    C.ArtifactKind.ISA_SIDECAR: (
        _engine("record_isa", "runs/isa/<kernel>.ISA + sidecar 源码 sha", "runs.isa"),
    ),
    # ── 测量 / 裁决 / 归因（S5） ────────────────────────────────────────
    C.ArtifactKind.RECEIPTS: (_engine("loop.py run", "runs/loop/*.jsonl + runs/receipts", "runs.receipts"),),
    C.ArtifactKind.BENCH: (
        _engine("loop.py run --bench-std", "results/bench_std.json", "bench_std"),
        _tool("compare_bench", "多变体对比输出"),
    ),
    C.ArtifactKind.ABLATION: (_tool("ablate", "runs/ablation/*.json", "runs.ablate"),),
    C.ArtifactKind.DIAGNOSIS: (_tool("check_diagnosis", "runs/diagnosis/*.json", "runs.diagnosis"),),
    C.ArtifactKind.CLOSED_LOOP: (_tool("check_closed_loop", "runs/closed-loop/*.json", "runs.closed_loop"),),
    C.ArtifactKind.VERDICT: (_engine("loop.py run（机器判定 decision）", "runs/loop/*.jsonl 的 decision 字段", "runs.verdict"),),
    # ── 沉淀（S6） ──────────────────────────────────────────────────────
    C.ArtifactKind.KNOWLEDGE_UPDATE: (_agent("sediment", "{card}/knowledge/*.json"),),
    C.ArtifactKind.SEDIMENT: (_tool("distill_knowledge", "{card}/knowledge/ + brief"),),
    C.ArtifactKind.STATUS: (_tool("engine_status", "loop.py status 快照"),),
}

#: **外部输入**（S0 之前就存在、不要求本会话产出；upstream 校验放行）。
#:
#: 只收「没有本会话生产者也不该有」的产物：SPEC 来自题面/definition.json 与
#: 卡外输入。IMPL_CODE 虽然卡内可能既有，但它同时有 agent 生产者，**不**进这里
#: （否则 ab_test 会在无实现时被放行，等于把门捅开）。
EXTERNAL_INPUTS: frozenset[C.ArtifactKind] = frozenset({C.ArtifactKind.SPEC})

#: task.upstream 的 ArtifactKind → StateSignature 谓词（**唯一**映射；decision/executor
#: 共用，禁止第二份）。未列的 kind 视为「无签名谓词」——调用方必须显式报错。
ARTIFACT_PREDICATE: Mapping[C.ArtifactKind, str] = {
    C.ArtifactKind.SPEC: "has_spec",
    C.ArtifactKind.BASELINE_RECEIPT: "has_baseline",
    C.ArtifactKind.ROOFLINE_SNAPSHOT: "has_roofline",
    C.ArtifactKind.PMC: "has_roofline",
    C.ArtifactKind.TRACE: "has_roofline",
    C.ArtifactKind.ISA: "has_roofline",
    C.ArtifactKind.ATT: "has_roofline",
    C.ArtifactKind.STACK: "has_roofline",
    C.ArtifactKind.DESIGN: "has_pending_candidates",
    C.ArtifactKind.ROUTE_DECISION: "has_pending_candidates",
    C.ArtifactKind.PLAN: "has_pending_candidates",
    C.ArtifactKind.IMPL_CODE: "has_impl",
    C.ArtifactKind.BUILD: "has_impl",
    C.ArtifactKind.ISA_SIDECAR: "has_isa",
    C.ArtifactKind.RECEIPTS: "has_records",
    C.ArtifactKind.BENCH: "has_records",
    C.ArtifactKind.CALIB: "has_records",
    C.ArtifactKind.VERDICT: "has_verdict",
    C.ArtifactKind.ABLATION: "has_verdict",
    C.ArtifactKind.CLOSED_LOOP: "has_verdict",
    C.ArtifactKind.DIAGNOSIS: "has_verdict",
    C.ArtifactKind.KNOWLEDGE_UPDATE: "has_verdict",
    C.ArtifactKind.SEDIMENT: "has_verdict",
    C.ArtifactKind.STATUS: "has_records",
}

#: upstream 谓词不成立时的可执行补齐动作（``rules.RULES`` 里同 rule_id 的兜底）。
UPSTREAM_HOW: Mapping[str, str] = {
    "has_spec": "先补卡面契约（task=card：contract/shapes/bench/baselines）",
    "has_baseline": "先写回 base 收据（task=promote，产出 BASELINE_RECEIPT）",
    "has_roofline": "先做 profile（task=analyze：derive.py 产出 roofline_snapshot）",
    "has_pending_candidates": "先登记待做候选（task=direction：编辑 candidates.yaml）",
    "has_impl": "先写实现并构建（task=implement：产出 IMPL_CODE/BUILD）",
    "has_isa": "先做 ISA 对账（task=isa：isa_probe 落 ISA_SIDECAR）",
    "has_records": "先跑一次测量（task=ab_test：产出 runs/loop 记录/收据）",
    "has_verdict": "先拿可 claim 的裁决（task=ab_test/paired：ACCEPTED*/CALIBRATION_ONLY）",
    "has_champion": "先定冠军（task=claim：knowledge/base/账本三源最小值）",
}


# ---------------------------------------------------------------------------
# 查询
# ---------------------------------------------------------------------------
def producers_for(kind: C.ArtifactKind | str) -> tuple[Producer, ...]:
    """某个 artifact 的全部生产者（kind 非法抛 ContractError；空元组=未登记）。"""
    artifact = kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    return PRODUCERS.get(artifact, ())


def is_external(kind: C.ArtifactKind | str) -> bool:
    """该 artifact 是否属于**外部输入**（upstream 校验放行）。"""
    artifact = kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    return artifact in EXTERNAL_INPUTS


def tool_ids(kind: C.ArtifactKind | str) -> tuple[str, ...]:
    """产该 artifact 的工具 id（按登记顺序；无工具生产者 → 空元组）。"""
    return tuple(
        producer.ref for producer in producers_for(kind)
        if producer.kind is ProducerKind.TOOL
    )


def predicate_for(kind: C.ArtifactKind | str) -> str:
    """upstream ArtifactKind → 签名谓词；未登记的直接报错（不静默当满足）。"""
    artifact = kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    try:
        return ARTIFACT_PREDICATE[artifact]
    except KeyError:
        raise C.contract_fail(
            "producers",
            "ArtifactKind=%r 没有签名谓词：新增 upstream 产物必须先在 "
            "ARTIFACT_PREDICATE 登记（否则门不知道该看哪个事实）" % (artifact.value,),
        ) from None


def _producer_hint(kind: C.ArtifactKind) -> str:
    """生产者提示（写进 how_to_satisfy：告诉 agent 该跑哪个工具/task）。"""
    rows = producers_for(kind)
    if not rows:
        return ""
    parts: list[str] = []
    for producer in rows:
        if producer.kind is ProducerKind.TOOL:
            parts.append("工具 %s" % producer.ref)
        elif producer.kind is ProducerKind.AGENT:
            parts.append("task=%s" % producer.ref)
        elif producer.kind is ProducerKind.ENGINE:
            parts.append("引擎 %s" % producer.ref)
        elif producer.kind is ProducerKind.EXTERNAL:
            parts.append("外部输入 %s" % producer.ref)
    return "；".join(parts)


def upstream_problem(
    kind: C.ArtifactKind | str,
    *,
    evidence: Iterable[Any] = (),
    signature: Any = None,
    retryable: bool = True,
) -> C.GateProblem | None:
    """判定一个 upstream 产物是否满足；不满足返回一条五字段 :class:`GateProblem`。

    满足条件（任一即可）：

    1. 调用方给了 ``signature`` 且对应谓词为真（decision 的 11 布尔事实）；
    2. 该 artifact 是**外部输入**（``is_external``；S0 前即存在）；
    3. ``evidence`` 里已有该 artifact（ArtifactKind 或 kind 字符串均可）。

    不满足时 ``rule_id = upstream.<谓词>``，三字段从 ``rules.RULES`` 取，
    ``how_to_satisfy`` 里附上生产者（tool/task/engine），让 agent 不用读源码。
    """
    artifact = (
        kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    )
    predicate = predicate_for(artifact)
    if signature is not None and bool(getattr(signature, predicate, False)):
        return None
    if artifact in EXTERNAL_INPUTS:
        return None
    present = {
        item if isinstance(item, C.ArtifactKind) else str(getattr(item, "value", item))
        for item in evidence
    }
    if artifact.value in present or artifact in present:
        return None
    hint = _producer_hint(artifact)
    how = rules.defaults("upstream." + predicate)["how_to_satisfy"]
    producer = tool_ids(artifact)
    if producer:
        how = "%s；生产者：%s" % (how, _producer_hint(artifact))
    elif hint:
        how = "%s；生产者：%s" % (how, hint)
    return rules.make(
        "upstream." + predicate,
        current="%s=false（evidence 里没有 %s）" % (predicate, artifact.value),
        threshold="上游产物 %s 存在（%s=true）" % (artifact.value, predicate),
        how_to_satisfy=how,
        retryable=retryable,
        message="task 需要 upstream=%s，但 %s=false" % (artifact.value, predicate),
    )


# ---------------------------------------------------------------------------
# 全量校验（T4：证据生产者矩阵）
# ---------------------------------------------------------------------------
def validate() -> list[str]:
    """全量检查生产者表：每个 kind 有生产者、tool id 合法、external 不自相矛盾。

    tool id 与 ``tools/registry.py`` 的 collects 对账**不在这里**做（pipeline 不
    import tools，P0-D 纪律）：由 ``tests/test_evidence_producers.py`` 用静态表
    双向对账。
    """
    problems: list[str] = []
    for kind in C.ArtifactKind:
        rows = PRODUCERS.get(kind, ())
        if not rows:
            problems.append("%s 没有生产者（R1 P0-3：evidence 必须有 owner）"
                            % kind.value)
            continue
        for producer in rows:
            if producer.kind is ProducerKind.TOOL:
                if not C.is_filled(producer.ref) or not _ID_RE.match(producer.ref):
                    problems.append("%s 的 tool 生产者 id 非法：%r"
                                    % (kind.value, producer.ref))
            elif producer.kind is ProducerKind.AGENT:
                if not C.is_filled(producer.ref) or not _ID_RE.match(producer.ref):
                    problems.append("%s 的 agent 生产者必须是 task_type：%r"
                                    % (kind.value, producer.ref))
            elif producer.kind is ProducerKind.EXTERNAL:
                if not C.is_filled(producer.ref):
                    problems.append("%s 的 external 生产者必须写来源" % kind.value)
    # 外部输入必须本身有 external 生产者声明（不许只放进 EXTERNAL_INPUTS）
    for kind in sorted(EXTERNAL_INPUTS, key=lambda item: item.value):
        if not any(p.kind is ProducerKind.EXTERNAL for p in PRODUCERS.get(kind, ())):
            problems.append("%s 在 EXTERNAL_INPUTS 但没有 external 生产者声明"
                            % kind.value)
    # 签名谓词必须覆盖全部 kind
    for kind in C.ArtifactKind:
        if kind not in ARTIFACT_PREDICATE:
            problems.append("%s 没有 ARTIFACT_PREDICATE（upstream 校验会不知所措）"
                            % kind.value)
    # 规则目录里 upstream.<谓词> 必须齐全
    for predicate in set(UPSTREAM_HOW):
        if ("upstream." + predicate) not in rules.RULES:
            problems.append("rules.RULES 缺 upstream.%s" % predicate)
    return problems
