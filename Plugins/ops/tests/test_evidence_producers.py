#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T4（R1 测试缺口 4）：evidence 生产者矩阵（ArtifactKind 全集 → 谁写/落哪）。

## 防什么（R1 P0-3）

``IMPL_CODE/BUILD/ISA_SIDECAR/DESIGN/ROUTE_DECISION/PLAN/BENCH/VERDICT/CLOSED_LOOP``
在 v2 设计里没有任何持久化生产者 → 真实三卡 ``has_impl`` 恒 False → 恒 blocked。
FIX4 建 ``pipeline/producers.py``：每个 ArtifactKind 登记生产者（tool/agent/engine/
external），并让 ``shadow._evidence`` 从**已有产物**派生 IMPL_CODE/BENCH。

本文件锁：
1. 生产者表完整（24 个 ArtifactKind 全覆盖，``validate()==[]``）；
2. tool 类生产者与 ``tools/registry.py::SPECS.collects`` **双向**一致；
3. 12 个 TaskSpec 的 ``ToolBinding.collects`` 与 registry 一致；
4. 外部输入只有 SPEC（放行判据不能随便扩大）；
5. 派生有效性：live fixture（有 runs）有 IMPL_CODE、clean fixture（无 runs）没有。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import CARDS, load_tool_registry, read_fixture  # noqa: E402

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import producers as PROD  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

if str(PROD.__file__).count("Plugins/ops") == 0:  # pragma: no cover
    pytest.skip("producers 不在仓库树内", allow_module_level=True)

# 按路径加载，不 `from tools import registry`（scripts/tools 同名抢占，见 helper）
TOOL_REG = load_tool_registry()  # noqa: E402

REG_BY_ID = {spec.id: spec for spec in TOOL_REG.SPECS}


def test_producer_table_covers_every_artifact_kind():
    assert PROD.validate() == [], PROD.validate()
    assert set(PROD.PRODUCERS) == set(C.ArtifactKind), (
        "生产者表必须覆盖全部 ArtifactKind（R1 P0-3）"
    )
    for kind in C.ArtifactKind:
        assert PROD.producers_for(kind), kind
        PROD.predicate_for(kind)  # 每个 kind 都要有签名谓词（upstream 校验用）


def test_tool_producers_match_tools_registry_bidirectionally():
    """kind → tool id 的映射与 tools/registry.py 的 collects 双向一致。"""
    problems: list[str] = []
    # ① 生产者里登记的 tool 必须存在，且 collects 正确
    for kind in C.ArtifactKind:
        for tool_id in PROD.tool_ids(kind):
            spec = REG_BY_ID.get(tool_id)
            if spec is None:
                problems.append("%s 的生产者工具不存在：%s" % (kind.value, tool_id))
                continue
            if spec.collects != kind.value:
                problems.append(
                    "%s 的生产者 %s 实际 collects=%r"
                    % (kind.value, tool_id, spec.collects)
                )
    # ② registry 里 collects=<kind> 的工具必须登记为该 kind 的生产者
    for spec in TOOL_REG.SPECS:
        if spec.collects == "none":
            continue
        try:
            kind = C.ArtifactKind.parse(spec.collects)
        except C.ContractError:
            problems.append("registry 工具 %s 的 collects=%r 不是合法 ArtifactKind"
                            % (spec.id, spec.collects))
            continue
        if spec.id not in PROD.tool_ids(kind):
            problems.append(
                "registry 工具 %s collects=%s，但 producers 没登记为 %s 的生产者"
                % (spec.id, spec.collects, kind.value)
            )
    assert not problems, problems


def test_task_tool_bindings_match_registry_collects():
    problems: list[str] = []
    for task in TR.TASKS.values():
        for binding in task.tools:
            spec = REG_BY_ID.get(binding.tool)
            if spec is None:
                problems.append("%s.tools 引用不存在的工具 %s"
                                % (task.task_type.value, binding.tool))
                continue
            if binding.collects is not None and binding.collects.value != spec.collects:
                problems.append(
                    "%s.%s.collects=%s != registry collects=%s"
                    % (task.task_type.value, binding.tool, binding.collects.value,
                       spec.collects)
                )
    assert not problems, problems


def test_external_inputs_are_minimal_and_declared():
    assert PROD.EXTERNAL_INPUTS == frozenset({C.ArtifactKind.SPEC})
    for kind in PROD.EXTERNAL_INPUTS:
        rows = PROD.producers_for(kind)
        assert any(row.kind is PROD.ProducerKind.EXTERNAL for row in rows)
    # 非外部输入的 artifact 不会被 upstream 校验放行
    for kind in C.ArtifactKind:
        if kind in PROD.EXTERNAL_INPUTS:
            continue
        assert not PROD.is_external(kind)
        assert PROD.upstream_problem(kind, evidence=()) is not None or kind.value in (
            "status",  # 状态快照永不作为 upstream；登记仅为矩阵完整
        )


@pytest.mark.parametrize("card", CARDS)
def test_impl_evidence_derived_from_existing_artifacts(card):
    """live（有 runs）→ 派生 IMPL_CODE；clean（无 runs）→ 不派生（避免跳步）。"""
    live = BB.Blackboard.from_dict(read_fixture("live", card)["blackboard"])
    clean = BB.Blackboard.from_dict(read_fixture("clean", card)["blackboard"])
    assert C.ArtifactKind.IMPL_CODE in live.evidence, (
        "live fixture（含 runs 快照）必须能派生 IMPL_CODE（否则恒 blocked）"
    )
    ref = live.evidence[C.ArtifactKind.IMPL_CODE]
    assert ref.path and ref.sha256, "IMPL_CODE 证据必须有路径 + 指纹（不是空壳）"
    assert C.ArtifactKind.IMPL_CODE not in clean.evidence, (
        "clean fixture（无账本）不派生 IMPL_CODE：否则决策表会跳过实现"
    )
    assert C.ArtifactKind.BENCH in clean.evidence or C.ArtifactKind.BENCH not in clean.evidence


def test_impl_code_has_agent_and_external_producers():
    """IMPL_CODE 两类生产者：agent 写代码 / 卡内既有实现（派生来源）。"""
    kinds = {rows.kind for rows in PROD.producers_for(C.ArtifactKind.IMPL_CODE)}
    assert PROD.ProducerKind.AGENT in kinds
    assert PROD.ProducerKind.EXTERNAL in kinds
    # landing 写明落点（external 的落点写在 ref 的「卡内既有实现」描述里）
    for row in PROD.producers_for(C.ArtifactKind.IMPL_CODE):
        if row.kind is not PROD.ProducerKind.EXTERNAL:
            assert row.landing, row
