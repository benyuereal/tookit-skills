#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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

    TOOL = "tool"          # tools/registry.py 里 collects=<kind> 的工具
    AGENT = "agent"        # agent 在 task 里直接写（代码/方案/知识）
    ENGINE = "engine"      # 引擎/脚本落盘（账本/收据/裁决）
    EXTERNAL = "external"  # 外部输入（题面/卡外文件；S0 前即存在）

@dataclass(frozen=True)
class Producer:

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

PRODUCERS: dict[C.ArtifactKind, tuple[Producer, ...]] = {
    C.ArtifactKind.SPEC: (
        _external("题面 definition.json / workload.jsonl / task.md（S0 之前就存在）"),
        _agent("card", "Plugins/ops/skills/<card>/{contract,shapes,candidates}.yaml"),
    ),
    C.ArtifactKind.BASELINE_RECEIPT: (
        _engine("persist", "runs/persist + baselines/base.json", "baselines.base"),
    ),
    C.ArtifactKind.ROOFLINE_SNAPSHOT: (
        _agent("analyze", "{card}/roofline.json"),
    ),
    # FIX17：PMC 的**真生产者**是 pmc_collect（真采集、落 runs/pmc/<ts>.json）；
    # pmc_counters 只列计数器清单、不落盘 —— 把它当生产者是 attempt-69 的死锁根源。
    C.ArtifactKind.PMC: (_tool("pmc_collect", "runs/pmc/*.json", "runs.pmc"),
                         _tool("pmc_counters", "计数器列名清单（不落盘，无证据）")),
    C.ArtifactKind.ISA: (_tool("isa_probe", "runs/isa/*.ISA", "runs.isa"),),
    C.ArtifactKind.TRACE: (_tool("kernel_trace", "runs/kernel-trace/*.json", "runs.kernel-trace"),),
    C.ArtifactKind.ATT: (_tool("att_trace", "runs/att/*.json", "runs.att"),),
    C.ArtifactKind.STACK: (_tool("kernel_stack", "runs/stack/*.json", "runs.stack"),),
    C.ArtifactKind.DESIGN: (_tool("design_space", "candidates.yaml / design 记录", ""),),
    C.ArtifactKind.CALIB: (_tool("measure_mode", "runs 口径记录", ""),),
    C.ArtifactKind.ROUTE_DECISION: (_agent("direction", "candidates.yaml 的 directions/candidates"),),
    C.ArtifactKind.PLAN: (
        _tool("derive_hip_plan", "runs/hip-plan/*.json", "runs.hip-plan"),
        _agent("implement", "卡内 kernels/ 方案（plan+实现同一步，设计 §4.2 第 6 行）"),
    ),
    C.ArtifactKind.IMPL_CODE: (
        _agent("implement", "{card}/variants/*.json + {card}/baselines/impl*.py"),
        _external("卡内既有实现（variants/*.json::impl_path / results/bench_std.json::impl_verified.path）"),
    ),
    C.ArtifactKind.BUILD: (_agent("implement", "{card}/kernels/build.sh + 构建日志"),),
    C.ArtifactKind.ISA_SIDECAR: (
        _engine("record_isa", "runs/isa/<kernel>.ISA + sidecar 源码 sha", "runs.isa"),
    ),
    C.ArtifactKind.RECEIPTS: (_engine("loop.py run", "runs/loop/*.jsonl + runs/receipts", "runs.receipts"),),
    C.ArtifactKind.BENCH: (
        _engine("loop.py run --bench-std", "results/bench_std.json", "bench_std"),
        _tool("compare_bench", "多变体对比输出"),
    ),
    C.ArtifactKind.ABLATION: (_tool("ablate", "runs/ablation/*.json", "runs.ablate"),),
    C.ArtifactKind.DIAGNOSIS: (_tool("check_diagnosis", "runs/diagnosis/*.json", "runs.diagnosis"),),
    C.ArtifactKind.CLOSED_LOOP: (_tool("check_closed_loop", "runs/closed-loop/*.json", "runs.closed_loop"),),
    C.ArtifactKind.VERDICT: (_engine("loop.py run（机器判定 decision）", "runs/loop/*.jsonl 的 decision 字段", "runs.verdict"),),
    C.ArtifactKind.KNOWLEDGE_UPDATE: (_agent("sediment", "{card}/knowledge/*.json"),),
    C.ArtifactKind.SEDIMENT: (_tool("distill_knowledge", "{card}/knowledge/ + brief"),),
    C.ArtifactKind.STATUS: (_tool("engine_status", "loop.py status 快照"),),
}

EXTERNAL_INPUTS: frozenset[C.ArtifactKind] = frozenset({C.ArtifactKind.SPEC})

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

def producers_for(kind: C.ArtifactKind | str) -> tuple[Producer, ...]:
    artifact = kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    return PRODUCERS.get(artifact, ())

def is_external(kind: C.ArtifactKind | str) -> bool:
    artifact = kind if isinstance(kind, C.ArtifactKind) else C.ArtifactKind.parse(kind)
    return artifact in EXTERNAL_INPUTS

def tool_ids(kind: C.ArtifactKind | str) -> tuple[str, ...]:
    return tuple(
        producer.ref for producer in producers_for(kind)
        if producer.kind is ProducerKind.TOOL
    )

def predicate_for(kind: C.ArtifactKind | str) -> str:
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

def validate() -> list[str]:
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
    for kind in sorted(EXTERNAL_INPUTS, key=lambda item: item.value):
        if not any(p.kind is ProducerKind.EXTERNAL for p in PRODUCERS.get(kind, ())):
            problems.append("%s 在 EXTERNAL_INPUTS 但没有 external 生产者声明"
                            % kind.value)
    for kind in C.ArtifactKind:
        if kind not in ARTIFACT_PREDICATE:
            problems.append("%s 没有 ARTIFACT_PREDICATE（upstream 校验会不知所措）"
                            % kind.value)
    for predicate in set(UPSTREAM_HOW):
        if ("upstream." + predicate) not in rules.RULES:
            problems.append("rules.RULES 缺 upstream.%s" % predicate)
    return problems
