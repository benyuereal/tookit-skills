#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T7（R1 测试缺口 7）：P4-A dirty × P5 —— 不可 claim 的记录不进 has_verdict。

## 防什么（R1 P1-2）

P4-A 把脏采样（GPU 争用窗口）标成 ``INCONCLUSIVE_DIRTY`` / ``base_trust`` 不可信；
v2 签名只有 ``has_records/has_verdict`` 两个布尔，**没有** claimable 计数。接线后
若把「有记录」当「有裁决」，脏窗口的数会被拿去做 claim/promote，浪费 attempt。

FIX4 的现状（如实锁定，不是假装修了）：
- ``has_verdict`` 只看 ``ledger.accepted`` / VERDICT 证据 / history 里 ACCEPTED，
  ``inconclusive``（含 INCONCLUSIVE_DIRTY）**不算**裁决 ⇒ 方向正确；
- 但「这条 dirty 记录需要重测」的显式信号（P4-A ``needs_remeasure``）还没进签名
  ⇒ 这半条缺口用 ``xfail`` 记录（R1 P1-2 未修，需 P4-A 接线）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import D, make_bb  # noqa: E402

from pipeline import blackboard as BB  # noqa: E402


def _dirty_bb(**flags):
    """构造「只有 INCONCLUSIVE 记录」的黑板（脏窗口采样；无 ACCEPTED）。"""
    base = dict(
        has_spec=True,
        has_roofline=True,
        has_impl=True,
        has_isa=True,
        has_pending_candidates=True,
        dirty=3,
    )
    base.update(flags)
    return make_bb(**base)


def test_inconclusive_only_records_do_not_count_as_verdict():
    bb = _dirty_bb()
    sig = D.signature(bb)
    assert sig.has_records is True
    assert sig.has_verdict is False, "INCONCLUSIVE/脏采样不能算 claimable 裁决"
    decision = D.next_task(bb)
    # 有记录但无裁决 + 冠军未定 ⇒ paired（继续测量确认），不是 claim/promote/deliver
    assert decision.task_type in {"ablate", "paired"}, decision.task_type
    assert decision.task_type not in {"claim", "promote", "deliver"}
    assert decision.command, "要求继续测量时必须有可执行命令"


def test_claim_requires_claimable_verdict_not_just_records():
    bb = _dirty_bb()
    decision = D.next_task(bb)
    assert "claim" not in decision.task_type
    # 显式给 has_verdict=true 才会走 claim（claimable 计数是唯一入口）
    claimable = _dirty_bb(has_verdict=True)
    assert D.next_task(claimable).blocked == ()
    assert D.next_task(claimable).task_type in {"claim", "promote"}


def test_ledger_summary_keeps_dirty_breakdown():
    """账本摘要必须分得出 accepted / inconclusive（不允许一条总数糊过去）。"""
    bb = _dirty_bb()
    ledger = bb.ledger
    assert ledger.total == ledger.accepted + ledger.rejected + ledger.inconclusive + ledger.other
    assert ledger.inconclusive == 3
    assert ledger.accepted == 0
    assert bb.validate() == []


@pytest.mark.xfail(
    strict=False,
    reason=(
        "R1 P1-2 未修：签名没有 claimable 计数 / needs_remeasure 字段，"
        "无法区分「历史 dirty 记录」与「本轮干净记录」；需 P4-A 把 base_trust/"
        "needs_remeasure 透传进 Blackboard（本轨只锁定现状，不硬改语义）"
    ),
)
def test_dirty_only_state_must_explicitly_demand_remeasure():
    """期望行为：只含 dirty 记录时 next 必须明说「重测」，而不只是 paired/ablate。"""
    bb = _dirty_bb()
    decision = D.next_task(bb)
    joined = " ".join(decision.reasons) + decision.retry_hint
    assert "重测" in joined or "INCONCLUSIVE_DIRTY" in joined
