#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T8（R1 测试缺口 8）：arm 拷贝历史 runs/ 后，历史记录不能当「本轮」。

## 防什么（R1 P1-2）

arm-C 自 2026-12-03 起把卡里的 ``runs/`` 也拷进工作目录（``arms/c.py``），而 P5-B
把 ``has_records`` 定义成「本轮账本有记录」⇒ 起跑即 ``has_records=true`` 且
``has_impl=false`` ⇒ 直接触发 ``state.records_without_impl``，还没开工就 blocked。

期望：签名应带「本轮 attempt 水位」（第一次出现于本次会话之后的记录才算本轮），
历史记录只作为 knowledge/画像，不进 ``has_records``。

FIX4 现状：``Blackboard`` 没有 attempt 水位（R1 P1-2 未修），所以：
- 一个非 xfail 用例**锁定当前行为**（历史 runs ⇒ blocked），保证「至少大声失败」；
- 一个 xfail 用例记录**期望行为**（历史记录不算本轮 ⇒ 正常路由 implement），
  等 P4-A/P1-2 接线后自动 xpass（提醒更新本文件）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import D, make_bb  # noqa: E402

from pipeline import blackboard as BB  # noqa: E402


def _carryover_bb():
    """模拟「arm 起跑时拷进历史 runs/」：有账本记录，但本轮还没任何实现。"""
    history = [
        # 历史 TrialRef（不是本轮产生的）
        BB.TrialRef(tag="impl-a", decision="ACCEPTED", cand_ms=0.18, base_ms=0.2),
    ]
    return make_bb(
        has_spec=True,
        has_roofline=True,
        has_pending_candidates=True,
        has_records=True,   # ← 来自被拷进来的历史 runs
        history=history,
        # 注意：没有 has_impl / has_verdict / has_champion / has_baseline
    )


def test_current_behavior_flags_carryover_as_blocked():
    """当前实现无法区分历史/本轮 ⇒ 报 state.records_without_impl（而非静默推进）。"""
    bb = _carryover_bb()
    sig = D.signature(bb)
    assert sig.has_records is True
    assert sig.has_impl is False
    decision = D.next_task(bb)
    rule_ids = [problem.rule_id for problem in decision.blocked]
    assert "state.records_without_impl" in rule_ids, rule_ids
    assert decision.command == ""
    # 至少：这条阻塞必须是可执行的「先实现」指引，而不是空话
    problem = [p for p in decision.blocked if p.rule_id == "state.records_without_impl"][0]
    assert "implement" in problem.how_to_satisfy
    assert problem.retry_hint


@pytest.mark.xfail(
    strict=False,
    reason=(
        "R1 P1-2 未修：Blackboard 没有 attempt 水位，无法区分「arm 拷进来的历史 runs」"
        "与「本轮记录」；期望 has_records=false ⇒ 正常路由 implement。"
        "需 P4-A/loop_run_eval 把 attempt 起点透传进签名（本轨不改 engine）"
    ),
)
def test_historical_runs_are_not_this_round_records():
    """期望行为：历史 runs 不算本轮 ⇒ 起跑状态按 implement 路由，不 blocked。"""
    bb = _carryover_bb()
    sig = D.signature(bb)
    assert sig.has_records is False, "历史记录不能算本轮记录（attempt 水位缺失 → xfail）"
    decision = D.next_task(bb)
    assert decision.task_type == "implement"
    assert decision.blocked == ()
