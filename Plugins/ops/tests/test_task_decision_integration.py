#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T1（R1 测试缺口 1）：真实 ``TASKS`` 注入 decision 的穷举/契约测试。

## 防什么（R1 P0-1 / P0-6）

- 以前 ``test_decision_table.py`` 只注入 fake duck-type TaskSpec，所以没发现
  「真实 TaskSpec 的 card.upstream=(SPEC)」会让 8/252 合法签名 card 自锁（P0-1）；
- ``DEFAULT_TASKS`` 与真实 ``TASKS`` 漂移 5/12 且没有注入测试（P0-6）。

本文件把两张表都注入一遍，逐签名比对；FIX4 已把两表对齐并把 SPEC 登记为
**外部输入**，所以期望是 **0 差异**（含 card 无卡状态可执行）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fix4_helpers import D, legal_signatures  # noqa: E402

from pipeline import producers as PROD  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402


def _rules(decision) -> list[str]:
    return [problem.rule_id for problem in decision.blocked]


def test_real_tasks_injection_matches_default_on_all_legal_signatures():
    """252 条合法签名 × 2 张表（DEFAULT_TASKS vs 真实 TASKS）：任务/阻塞/命令一致。"""
    legal = legal_signatures()
    assert len(legal) == 252
    diffs: list[tuple[dict, object, object]] = []
    for sig in legal:
        default_decision = D.next_task(sig)
        real_decision = D.next_task(sig, tasks=TR.TASKS)
        if (
            default_decision.task_type != real_decision.task_type
            or _rules(default_decision) != _rules(real_decision)
            or default_decision.command != real_decision.command
        ):
            diffs.append((sig.to_dict(), default_decision, real_decision))
    assert not diffs, (
        "真实 TASKS 注入后与 DEFAULT_TASKS 有差异（P0-6 双真源）：%r"
        % [(row[0], row[1].task_type, row[2].task_type, _rules(row[1]), _rules(row[2]))
           for row in diffs[:5]]
    )


def test_card_no_longer_self_locks_with_real_taskspec():
    """P0-1：无卡状态（has_spec=false）时 card 必须可执行（SPEC 是外部输入）。"""
    sig = D.StateSignature()  # 全部 False：最极端的「空卡」状态
    for tasks in (None, TR.TASKS):
        decision = D.next_task(sig, tasks=tasks)
        assert decision.task_type == "card"
        assert decision.blocked == (), (tasks, [p.rule_id for p in decision.blocked])
        assert decision.command, "card 命令不能为空"
        assert "op_bootstrap.py" in decision.command and "--from-task" in decision.command
        assert "{card}" in decision.command, "占位符统一 {card}（P0-4）"


def test_spec_is_registered_external_input():
    """SPEC 由题面/definition.json 提供（S0 前即存在），不是本会话产物。"""
    from pipeline import contracts as C

    assert PROD.EXTERNAL_INPUTS == frozenset({C.ArtifactKind.SPEC})
    rows = PROD.producers_for(C.ArtifactKind.SPEC)
    assert any(producer.kind is PROD.ProducerKind.EXTERNAL for producer in rows)
    assert PROD.upstream_problem(C.ArtifactKind.SPEC, signature=D.StateSignature()) is None


def test_every_task_upstream_has_producer_and_predicate():
    """12 类 task 的每个 upstream 都必须有「谓词 + 生产者」（P0-3 闭合）。"""
    problems: list[str] = []
    for task in TR.TASKS.values():
        for kind in task.upstream:
            try:
                PROD.predicate_for(kind)
            except Exception as exc:  # noqa: BLE001
                problems.append("%s.upstream=%s 缺谓词：%s" % (task.task_type.value, kind, exc))
            if not PROD.producers_for(kind):
                problems.append("%s.upstream=%s 无生产者" % (task.task_type.value, kind))
    assert not problems, problems


def test_task_registry_matches_decision_canonical_list():
    assert [task.value for task in TR.TaskType] == list(D.CANONICAL_TASKS)
    assert tuple(TR.TASKS) == tuple(TR.TaskType)
