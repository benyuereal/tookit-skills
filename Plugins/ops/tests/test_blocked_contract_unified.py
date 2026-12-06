#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T9（R1 测试缺口 9）：blocked 输出**单一契约**（五字段 + rule_id 在规则目录）。

## 防什么（R1 P1-1 / P1-9）

以前三层各造一套 blocked：
- decision：7 字段（rule_id/severity/message/threshold/current/how_to_satisfy/retryable），
  无 retry_hint；
- executor：8 字段（多 retry_hint），rule_id 前缀 ``executor.upstream.missing.*``；
- compose：8 字段 + source，原样拼接上面两套。

对 agent 的后果是同一件事三个名字、三份补齐指引。FIX4 统一为
``contracts.GateProblem``（对外五字段 = P4-C ``FIELDS``）+ ``rules.RULES`` 目录。

本文件锁：
1. decision 252 合法签名穷举：每条 blocked 都能过 ``rules.validate_problem``；
2. blocked JSON 的键**精确等于**五字段（多一个都不行）；
3. executor 与 decision 对同一缺口给**同一 rule_id**；
4. compose 汇总行 = 五字段 + source，且 source 只有三层；
5. rule_id 前缀都在 ``rules.RULE_PREFIXES`` 登记。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fix4_helpers import D, legal_signatures, make_bb  # noqa: E402

from pipeline import compose as CP  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import executor as EX  # noqa: E402
from pipeline import rules  # noqa: E402


def test_all_exhaustive_blocked_problems_follow_unified_contract():
    legal = legal_signatures()
    assert len(legal) == 252
    blocked_count = 0
    for sig in legal:
        decision = D.next_task(sig)
        for problem in decision.blocked:
            blocked_count += 1
            assert isinstance(problem, C.GateProblem), type(problem)
            problems = rules.validate_problem(problem)
            assert not problems, (sig.to_dict(), problems)
            payload = problem.to_dict()
            assert tuple(payload) == C.GATE_PROBLEM_FIELDS
            assert set(payload) == set(C.GATE_PROBLEM_FIELDS)
        if decision.blocked:
            assert decision.command == ""
            assert all(problem.rule_id in rules.RULES for problem in decision.blocked)
    assert blocked_count > 0, "穷举里必须出现 blocked（否则本测试没覆盖面）"


def test_decision_to_json_blocked_rows_are_exactly_five_fields():
    sig = D.StateSignature(blocked=True, has_spec=False)
    payload = D.next_task(sig).to_json()
    assert payload["blocked"], payload
    for row in payload["blocked"]:
        assert tuple(row) == C.GATE_PROBLEM_FIELDS, row
        assert row["rule_id"] and row["how_to_satisfy"] and row["retry_hint"]


def test_executor_and_decision_share_rule_ids_for_same_gap():
    """同一缺口：decision 与 executor 的 rule_id 必须相同（P1-9：不许两套名字）。"""
    bb = make_bb(has_spec=True, has_roofline=True, has_impl=True)  # 缺 PLAN/候选
    result = CP.plan_next(bb)
    assert result.decision.task_type == "ab_test"
    decision_rules = [problem.rule_id for problem in result.decision.blocked]
    execution_rules = [problem.rule_id for problem in result.execution.blocked]
    assert decision_rules and execution_rules
    assert decision_rules == execution_rules, (decision_rules, execution_rules)
    assert all(rule_id.startswith("upstream.") for rule_id in execution_rules)


def test_compose_blocked_rows_are_five_fields_plus_source():
    bb = make_bb(has_spec=True, has_roofline=True, has_impl=True)
    result = CP.plan_next(bb)
    rows = result.blocked
    assert rows, "缺 upstream 时组合层 blocked 不能为空"
    allowed = set(C.GATE_PROBLEM_FIELDS) | {"source"}
    for row in rows:
        assert set(row) == allowed, row
        assert tuple(key for key in row if key != "source") == C.GATE_PROBLEM_FIELDS
        assert row["source"] in {"decision", "execution", "compose"}
        assert row["rule_id"] in rules.RULES
        assert rules.validate_problem(
            C.GateProblem.from_dict({key: row[key] for key in C.GATE_PROBLEM_FIELDS})
        ) == []
    assert {row["source"] for row in rows} >= {"decision", "execution"}


def test_rule_prefixes_registered():
    """所有产出的 rule_id 前缀必须在 rules.RULE_PREFIXES 里登记（可分类/可 grep）。"""
    legal = legal_signatures()
    prefixes = set()
    for sig in legal:
        for problem in D.next_task(sig).blocked:
            prefixes.add(problem.rule_id.split(".")[0])
    # 动态构造一个 purpose 守卫 + compose 问题，补齐前缀覆盖面
    bb = make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True,
                 purpose="ablation")
    for problem in D.next_task(bb).blocked:
        prefixes.add(problem.rule_id.split(".")[0])
    assert prefixes, "没有采到 rule_id"
    unknown = prefixes - set(rules.RULE_PREFIXES)
    assert not unknown, "未登记的 rule_id 前缀：%r" % sorted(unknown)
    # 规则目录每条都必须是可造出的 GateProblem（三字段非空）
    for rule_id in rules.RULES:
        problem = rules.make(rule_id)
        assert rules.validate_problem(problem) == [], rule_id
        assert tuple(problem.to_dict()) == C.GATE_PROBLEM_FIELDS


def test_gate_problem_rejects_bad_rule_and_unknown_rule_id():
    import pytest

    with pytest.raises(C.ContractError):
        C.GateProblem(rule_id="")
    with pytest.raises(C.ContractError):
        C.GateProblem(rule_id="Not A Rule")
    with pytest.raises(C.ContractError):
        rules.make("no.such_rule")
    # 五字段顺序/JSON 往返
    problem = rules.make("upstream.has_impl")
    assert C.GateProblem.from_dict(problem.to_dict()) == problem
