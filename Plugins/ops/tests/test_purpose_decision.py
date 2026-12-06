#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T6（R1 测试缺口 6）：P4-B purpose × P5 —— 豁免用途候选不得被推荐去主张。

## 防什么（R1 P0-7）

P4-B（``wip/p4-purpose @8ed83ec``）封的是「把想做的实现挂到 ``purpose:
ablation``/``calibration`` 上绕过语言/层门，再被 claim/promote 当成真胜利」。
但 Blackboard 的 ``CandidateState`` 没有 purpose，接线后 P5 的 ``next_task`` 只看
status ⇒ 后门重开（真实三卡都有豁免候选：moe 1+2、flash 1、silu 2+1）。

FIX4：``CandidateState.purpose``（白名单/豁免集与 ``engine/purpose_policy.py`` 同源）
+ ``decision`` 后置守卫 ``purpose.exempt_candidates``。

本文件锁：
1. purpose 白名单/归一（缺省=performance，normal 是别名，非法值不被猜成豁免）；
2. Blackboard JSON 往返带 purpose；
3. 只剩豁免候选时：implement/claim/promote 被阻塞且 rule_id 在 rules 目录；
4. 有正常候选时不误伤；
5. 与 engine purpose_policy.py 的常量一致性（P4-B 合入后自动生效）。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import REPO, make_bb  # noqa: E402

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import decision as D  # noqa: E402
from pipeline import rules  # noqa: E402


def test_purpose_constants_and_normalization():
    assert C.NORMAL_PURPOSE == "performance"
    assert C.PURPOSES == ("performance", "ablation", "calibration")
    assert C.EXEMPT_PURPOSES == frozenset({"ablation", "calibration"})
    assert C.normalize_purpose("") == "performance"          # 缺省 = normal
    assert C.normalize_purpose("normal") == "performance"     # 别名
    assert C.normalize_purpose("performance") == "performance"
    assert C.normalize_purpose("ablation") == "ablation"
    assert C.normalize_purpose("calibration") == "calibration"
    assert C.normalize_purpose("NORMAL") == "performance"     # 大小写归一
    assert C.normalize_purpose("bogus") == ""                 # 非法值不猜
    assert not C.is_exempt_purpose("bogus")                   # 非法值也不算豁免
    assert C.is_exempt_purpose("calibration")


def test_candidate_state_purpose_roundtrip_and_validation():
    candidate = BB.CandidateState(id="c1", status="todo", direction="x",
                                  purpose="ablation")
    assert candidate.purpose == "ablation"
    payload = candidate.to_dict()
    assert payload["purpose"] == "ablation"
    assert BB.CandidateState.from_dict(payload) == candidate
    # 旧 JSON（没有 purpose 字段）按 performance 读（schema 只加字段）
    legacy = dict(payload)
    legacy.pop("purpose")
    assert BB.CandidateState.from_dict(legacy).purpose == "performance"
    # 非法 purpose 显式报错（不许静默当豁免/当正常）
    bad = BB.CandidateState(id="c2", purpose="bogus")
    assert any("purpose" in problem for problem in bad.validate()), bad.validate()


def test_blackboard_purpose_roundtrip():
    bb = make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True,
                 purpose="calibration")
    payload = bb.to_dict()
    assert payload["candidates"][0]["purpose"] == "calibration"
    assert BB.Blackboard.from_dict(payload) == bb
    assert bb.validate() == []


def _assert_blocked_by_purpose(bb, expected_task: str) -> None:
    decision = D.next_task(bb)
    assert decision.task_type == expected_task, decision.task_type
    rule_ids = [problem.rule_id for problem in decision.blocked]
    assert "purpose.exempt_candidates" in rule_ids, rule_ids
    problem = [p for p in decision.blocked if p.rule_id == "purpose.exempt_candidates"][0]
    assert rules.validate_problem(problem) == []
    assert problem.retry_hint and "purpose" in problem.how_to_satisfy
    assert decision.command == "", "被阻塞时不许给命令"


def test_exempt_only_candidates_block_implement():
    bb = make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True,
                 purpose="ablation")
    assert D.next_task(bb).task_type == "implement"
    _assert_blocked_by_purpose(bb, "implement")


def test_exempt_only_candidates_block_claim_and_promote():
    claim_bb = make_bb(
        has_spec=True, has_roofline=True, has_pending_candidates=True,
        purpose="calibration", has_impl=True, has_isa=True, has_records=True,
        has_verdict=True,
    )
    assert D.next_task(claim_bb).task_type == "claim"
    _assert_blocked_by_purpose(claim_bb, "claim")

    promote_bb = make_bb(
        has_spec=True, has_roofline=True, has_pending_candidates=True,
        purpose="ablation", has_impl=True, has_isa=True, has_records=True,
        has_verdict=True, has_champion=True,
    )
    assert D.next_task(promote_bb).task_type == "promote"
    _assert_blocked_by_purpose(promote_bb, "promote")


def test_performance_candidate_is_not_blocked():
    bb = make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True,
                 purpose="performance")
    decision = D.next_task(bb)
    assert decision.task_type == "implement"
    assert decision.blocked == ()
    assert decision.command

    normal = make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True,
                     purpose="normal")
    assert D.next_task(normal).blocked == ()


def test_guard_does_not_apply_to_deliver_or_sediment():
    """P4-B 守卫只挡「主张收益」的 task（implement/claim/promote），不挡收尾。"""
    bb = make_bb(
        has_spec=True, has_roofline=True, has_pending_candidates=True,
        purpose="ablation", has_impl=True, has_isa=True, has_records=True,
        has_verdict=True, has_champion=True, has_baseline=True,
    )
    decision = D.next_task(bb)
    assert decision.task_type == "deliver"
    assert decision.blocked == ()


def test_purpose_whitelist_matches_engine_purpose_policy_when_present():
    """P4-B 合入后（engine/purpose_policy.py 存在）自动锁常量一致；未合入则 skip。"""
    policy = REPO / "Plugins/ops/engine/purpose_policy.py"
    if not policy.is_file():
        pytest.skip("engine/purpose_policy.py 未合入（P4-B 分支未接）：常量一致性待合入时生效")
    tree = ast.parse(policy.read_text(encoding="utf-8"))
    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "NORMAL_PURPOSE", "PURPOSE_WHITELIST", "EXEMPT_PURPOSES",
                ):
                    try:
                        found[target.id] = ast.literal_eval(node.value)
                    except ValueError:  # frozenset(...) 形式单独处理
                        pass
    if "NORMAL_PURPOSE" not in found:
        pytest.skip("engine/purpose_policy.py 结构变化，无法静态比对")
    assert found["NORMAL_PURPOSE"] == C.NORMAL_PURPOSE
    whitelist = set(found.get("PURPOSE_WHITELIST") or ())
    assert whitelist - {"normal"} == set(C.PURPOSES), (whitelist, C.PURPOSES)
    exempt = found.get("EXEMPT_PURPOSES")
    if isinstance(exempt, (set, frozenset)):
        assert frozenset(exempt) == C.EXEMPT_PURPOSES
