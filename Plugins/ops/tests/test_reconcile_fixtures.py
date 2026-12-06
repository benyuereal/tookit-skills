#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T5（R1 测试缺口 5）：真实卡对账**工件化**（固定 Blackboard fixture，不读工作树）。

## 防什么（R1 P0-5）

旧 slow 对账直接读真实卡目录 + **未跟踪的 runs/**：干净树 5 match/1 explained，
运行态 decision 2 failed、compose 2 failed —— 合入带 runs 的仓库/CI 必红。

FIX4 把对账数据固化成 ``tests/fixtures/live_cards/<env>__<card>.json``：

- ``blackboard``：``shadow.build_blackboard(卡)`` 的完整 ``to_dict()`` 快照（含 runs
  快照带来的 ledger/history/evidence）；
- ``nextstep_plan``：同一时刻 engine ``nextstep.plan_next(卡)`` 的 task/blocked_by
  （对账的「另一侧」冻结值）；
- ``expected``：FIX4 后 ``decision.next_task`` / ``compose.plan_next`` 的输出。

两个环境各 3 张卡：
- ``live``：真实仓库（有 379/24/23 条 runs 记录）；
- ``clean``：干净 clone（无 runs/，只有 git 跟踪的卡面）。

对账规则（6 条比较 = 3 卡 × task_type/blocked 两维）：
- ``clean`` 环境必须保持 R1 基线 **5 match / 1 explained**（silu 的 fix 分支）；
- ``live`` 环境的差异必须逐条有**具体解释**（不是「口径不同」一句话）；
- blocked 维三卡必须 match（两边都不阻塞 —— P0-3 修复的验收）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import CARDS, read_fixture  # noqa: E402

from pipeline import blackboard as BB  # noqa: E402
from pipeline import compose as CP  # noqa: E402
from pipeline import decision as D  # noqa: E402

#: task_type 维差异的**具体**解释（key: env + card）。空串 = 期望 match。
TASK_EXPLAIN: dict[tuple[str, str], str] = {
    ("clean", "op-moe-layer-l1"): "",
    ("clean", "op-flash-mla"): "",
    ("clean", "op-silu-mul"): (
        "nextstep 的 fix 是「预检可修」异常分支；v2 的 12 类 TaskSpec 没有 fix，"
        "P5 按主链给 implement。该差异由 blocked[] 表达（P4-C 可解释阻塞），"
        "11 个签名字段看不到预检细节。"
    ),
    ("live", "op-moe-layer-l1"): (
        "P5 从持久化产物派生 IMPL_CODE（variants/*.json::impl_path）⇒ has_impl=true，"
        "沿主链走到 deliver；nextstep 要求**本轮**impl 记录，故仍给 implement。"
        "同一事实两套判据，属 FIX4 P0-1 的预期差异（派生证据只用于消解"
        " records_without_impl 矛盾，不伪造本轮记录）。"
    ),
    ("live", "op-flash-mla"): "",
    ("live", "op-silu-mul"): (
        "P5 认为冠军已定、base 未写回 ⇒ promote；nextstep 认为可交付 ⇒ deliver。"
        "差异根因：silu 无 baselines/base.json（has_baseline=false），"
        "两边对「交付前是否必须先 promote」的口径不同（P2 需定单一判据）。"
    ),
}

#: blocked 维差异解释（应全为 match；保留结构以便未来显式登记）。
BLOCKED_EXPLAIN: dict[tuple[str, str], str] = {}


def _load(env: str, card: str):
    data = read_fixture(env, card)
    bb = BB.Blackboard.from_dict(data["blackboard"])
    return data, bb


@pytest.mark.parametrize("env", ["clean", "live"])
@pytest.mark.parametrize("card", CARDS)
def test_fixture_decision_and_compose_match_expected(env, card):
    """冻结输出：decision/compose 与 fixture 里记录的期望逐项一致。"""
    data, bb = _load(env, card)
    expected = data["expected"]

    decision = D.next_task(bb)
    assert decision.task_type == expected["decision_task"]
    assert [p.rule_id for p in decision.blocked] == expected["decision_blocked"]
    assert decision.blocked == (), "P0-3 验收：真实卡决策不得恒 blocked"
    assert decision.command, "无阻塞时必须给命令"

    result = CP.plan_next(bb)
    assert result.task_type == expected["compose_task"]
    assert result.execution.kind == expected["compose_kind"]
    assert list(result.blocked_rule_ids) == expected["compose_blocked"]
    assert result.executable is expected["compose_executable"]
    assert result.prompt.strip(), "组合层必须产出可读 prompt"
    assert result.prompt_lines <= CP.MAX_PROMPT_LINES


def test_reconcile_six_comparisons_with_frozen_nextstep_plans():
    """6 条比较（3 卡 × task_type/blocked）：逐条 match 或 explained（有具体原因）。"""
    rows: list[dict] = []
    for env in ("clean", "live"):
        for card in CARDS:
            data, bb = _load(env, card)
            decision = D.next_task(bb)
            plan = data["nextstep_plan"]
            plan_task = plan["task_type"]
            ours_blocked = [p.rule_id for p in decision.blocked]
            plan_blocked = list(plan["blocked_by"])

            task_explain = TASK_EXPLAIN.get((env, card), "")
            rows.append({
                "env": env,
                "card": card,
                "key": "task_type",
                "ours": decision.task_type,
                "plan": plan_task,
                "match": decision.task_type == plan_task,
                "explain": task_explain,
            })
            # nextstep 的 blocked_by 是「补上游操作」；两边都无阻塞才算 match
            blocked_match = (not ours_blocked) and (not plan_blocked)
            rows.append({
                "env": env,
                "card": card,
                "key": "blocked",
                "ours": ours_blocked,
                "plan": plan_blocked,
                "match": blocked_match,
                "explain": BLOCKED_EXPLAIN.get((env, card), ""),
            })

    assert len(rows) == 12, "对账必须 12 条（2 环境 × 3 卡 × 2 维）"
    for row in rows:
        if row["match"]:
            assert not row["explain"], "match 的行不该有解释：%r" % (row,)
        else:
            assert row["explain"].strip(), "不一致但没解释：%r" % (row,)
            assert len(row["explain"]) >= 20, "解释太敷衍：%r" % (row,)

    # blocked 维（6 条）必须全部 match：P0-3 修复后两边都不阻塞
    blocked_rows = [row for row in rows if row["key"] == "blocked"]
    assert len(blocked_rows) == 6
    assert all(row["match"] for row in blocked_rows), blocked_rows

    # clean 环境（R1 原验收基线）保持 5 match / 1 explained
    clean_task = [row for row in rows if row["env"] == "clean" and row["key"] == "task_type"]
    assert sum(row["match"] for row in clean_task) == 2, clean_task
    assert sum(not row["match"] for row in clean_task) == 1, clean_task
    clean_blocked = [row for row in rows if row["env"] == "clean" and row["key"] == "blocked"]
    assert all(row["match"] for row in clean_blocked)
    assert sum(row["match"] for row in clean_task) + sum(
        row["match"] for row in clean_blocked) == 5, "clean 基线必须是 5 match / 1 explained"


def test_fixtures_are_self_contained_and_do_not_read_worktree():
    """对账只依赖 fixture JSON：路径指向快照来源但不要求它存在/未变。"""
    import json

    for env in ("clean", "live"):
        for card in CARDS:
            raw = read_fixture(env, card)
            assert raw["schema"] == 1
            assert raw["card"] == card and raw["env"] == env
            assert "blackboard" in raw and "nextstep_plan" in raw and "expected" in raw
            # 能用 from_dict 往返（schema 兼容；旧字段只加不改）
            bb = BB.Blackboard.from_dict(json.loads(json.dumps(raw["blackboard"])))
            assert bb.to_dict()["schema"] == 1
