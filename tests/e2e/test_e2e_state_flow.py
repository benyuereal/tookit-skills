# -*- coding: utf-8 -*-
"""E2E-2 · 状态流：card → analyze → direction → implement 的路由与 blocked 可解释性。

## 守什么

`next --json` 是 agent 的「下一步」；它除了给动作，还要**说清为什么**。
本文件用四张逐级加产物的临时卡（状态签名见 `conftest.make_card`）断言：

1. **路由**：卡骨架缺件 → `card`；缺分析 → `analyze`；队列空 → `direction`；
   候选变体未实现 → `implement`；变体已实现 → `ab_test`（`action=run`）。
   这是 12 类 task_type 判定器的**生命周期顺序**，不是某个函数的内部细节。
2. **rc 语义**：`next` 的退出码是路由信号（`loop_views.py::cmd_next`）：
   `action ∈ {run, baseline, implement, explore}` → rc=0，其余 → rc=1。
   锁住这条，防止哪天把「需要人补上游」误改成 0（agent 会以为可以执行）。
3. **blocked 可解释**：`blocked_by` 非空时每条都是非空中文串，且
   `detail.need` / `detail.problems` / `manual_steps` 给出**可执行**的补齐清单。
4. **action 兼容别名**：`ab_test→run` / `direction→explore` / `deliver→report`，
   其余同名（老调用方只认 action）。

## 纪律

四张卡都在 `tmp_path` 里现造；不跑 GPU、不跑 `loop.py run`、不改仓库真实卡。
"""
from __future__ import annotations

import pytest

#: 生命周期顺序（状态签名推进的方向；判定器短路顺序见 plan/decisions.py）
_LIFECYCLE = ["card", "analyze", "direction", "implement", "ab_test"]

#: 老字段 action 是 task_type 的兼容别名（见 plan/decisions.py 文档串）
_ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

#: `next` 的 rc 契约（loop_views.py::cmd_next 的尾部 return）
_RC0_ACTIONS = ("run", "baseline", "implement", "explore")


def _next(card, loop_cli):
    return loop_cli.json(card, "next", "--json")


def _assert_rc_contract(action, rc):
    """rc 是路由信号：只有「能直接执行下一步」的 action 才返回 0。"""
    expect = 0 if action in _RC0_ACTIONS else 1
    assert rc == expect, (
        "next 的 rc 契约不符：action=%r 应 rc=%d（实际 %r）—— "
        "见 loop_views.py::cmd_next 尾部 return" % (action, expect, rc))


# ---------------------------------------------------------------------------
# ① 状态签名生命周期：四级路由
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("state,expected_type,expected_action", [
    ("bootstrap", "card", "card"),
    ("analyze", "analyze", "analyze"),
    ("direction", "direction", "explore"),
    ("implement", "implement", "implement"),
    ("runnable", "ab_test", "run"),
])
def test_state_signature_routes_lifecycle(card_factory, loop_cli, state,
                                          expected_type, expected_action):
    """逐级加产物，`next` 的 task_type 按生命周期推进（状态签名契约）。"""
    card = card_factory(state)
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == expected_type, (
        "状态 %r 应路由到 task_type=%r，实际 %r\nreason=%r\nblocked_by=%r"
        % (state, expected_type, plan["task_type"],
           plan.get("reason"), plan.get("blocked_by")))
    assert plan["action"] == expected_action
    assert plan["action"] == _ACTION_ALIAS.get(plan["task_type"], plan["task_type"])
    _assert_rc_contract(plan["action"], rc)
    assert plan["task_type"] in _LIFECYCLE, "task_type 不在生命周期表里：%r" % plan["task_type"]


def test_lifecycle_order_is_monotonic(card_factory, loop_cli):
    """同一张卡逐级加产物，task_type 只能沿生命周期**向前**走（不倒退/不跳步过分析）。

    每个状态用**独立目录**：只读命令（status/next）也会在卡里建空 `runs/loop/`，
    复用目录会让 `has_run` 从 True 起跳、把后面的状态判成 sediment/fix。
    """
    order = {name: i for i, name in enumerate(_LIFECYCLE)}
    seen = []
    for state in ("bootstrap", "analyze", "direction", "implement", "runnable"):
        card = card_factory(state, root="state-" + state)
        _, plan = _next(card, loop_cli)
        seen.append(plan["task_type"])
        assert plan["task_type"] in order, "未知 task_type：%r" % plan["task_type"]
    ranks = [order[t] for t in seen]
    assert ranks == sorted(ranks), "生命周期出现倒退：%r" % list(zip(seen, ranks))
    assert seen[0] == "card" and seen[-1] == "ab_test"


# ---------------------------------------------------------------------------
# ② blocked 可解释性
# ---------------------------------------------------------------------------

def test_card_state_blocked_explainable(card_factory, loop_cli):
    """卡骨架缺件：blocked_by 非空 + detail.need 给出人该补什么（不能只说「缺」）。"""
    card = card_factory("bootstrap")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "card"
    assert rc == 1
    blocked = plan.get("blocked_by") or []
    assert blocked, "卡骨架缺件时 blocked_by 不能为空（agent 得知道为什么不可达）"
    for item in blocked:
        assert isinstance(item, str) and item.strip(), "blocked_by 里不能有空串：%r" % (blocked,)
    assert any("缺" in item for item in blocked), \
        "blocked_by 应说明缺什么：%r" % (blocked,)
    need = (plan.get("detail") or {}).get("need") or []
    assert need, "card 状态必须给 detail.need（人该补哪些文件/产物）"
    for item in need:
        assert isinstance(item, str) and item.strip()
    joined = "\n".join(need)
    assert "definition.json" in joined or "workload.jsonl" in joined, (
        "detail.need 应点名缺失的题面输入：%r" % (need,))


def test_blocked_analyze_explainable(card_factory, loop_cli):
    """roofline 存在但 layer 不可消费：analyze 拦住下游，并说清是哪份产物不可用。"""
    card = card_factory("blocked")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "analyze"
    assert rc == 1, "分析层被 blocked 时 rc 应为 1（不可执行下一步）"
    blocked = plan.get("blocked_by") or []
    assert blocked, "roofline 不可消费时 blocked_by 必须非空"
    joined = "\n".join(blocked)
    assert "roofline" in joined or "layer" in joined, (
        "blocked_by 应点名 roofline/layer 不可用：%r" % (blocked,))
    # 可解释：reason 也给出人话（不只是错误码）
    assert plan["reason"].strip()
    assert "layer" in plan["reason"] or "分析" in plan["reason"], \
        "analyze 的 reason 没解释清楚：%r" % plan["reason"]


def test_implement_state_manual_steps_explainable(card_factory, loop_cli):
    """implement 是「只有人能做的事」：cmd 可以为空，但必须给出 manual_steps。"""
    card = card_factory("implement")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "implement"
    assert rc == 0
    assert plan["blocked_by"] == [], "implement 本身可达，不该被 blocked"
    detail = plan.get("detail") or {}
    steps = detail.get("manual_steps") or []
    assert isinstance(steps, list) and steps, (
        "implement 必须给 detail.manual_steps（agent 照着做的步骤），实际 %r" % (detail,))
    for step in steps:
        assert isinstance(step, str) and step.strip()
    assert any("VARIANTS" in step or "变体" in step for step in steps), (
        "manual_steps 应说清「实现变体并登记进 VARIANTS」：%r" % (steps,))
    assert "不可用" in plan["reason"] or "实现" in plan["reason"]


def test_direction_state_gives_executable_cmd(card_factory, loop_cli):
    """direction 状态必须给一条**真能执行**的出题命令（不许拿散文冒充 cmd）。"""
    card = card_factory("direction")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "direction"
    assert rc == 0
    assert plan["blocked_by"] == []
    cmd = plan["cmd"]
    assert cmd.startswith("python3 "), "direction 的 cmd 不是可执行命令：%r" % cmd
    assert "explore.py" in cmd, "direction 的 cmd 应调用出题器 explore.py：%r" % cmd
    assert card.name in cmd, "cmd 里应带真实卡路径（复制即跑）：%r" % cmd


# ---------------------------------------------------------------------------
# ③ 路由契约：required_actions / upstream / downstream
# ---------------------------------------------------------------------------

def test_required_actions_contract(card_factory, loop_cli):
    """`detail.required_actions` 是 Stop 钩子对账用的机器清单：每条必须带 kind。

    不是每个判定都填这张表（例如 ab_test 的「动作」就是 cmd 本身），所以只锁
    **结构契约**：存在、是 list、非空条目必须可对账；有对应的状态再断言语义。
    """
    for state in ("analyze", "direction", "implement", "runnable"):
        card = card_factory(state, root="ra-" + state)
        _, plan = _next(card, loop_cli)
        detail = plan.get("detail") or {}
        actions = detail.get("required_actions")
        assert isinstance(actions, list), (
            "%s：detail.required_actions 必须是 list（实际 %r）" % (state, actions))
        for item in actions:
            assert isinstance(item, dict), (
                "%s：required_actions 条目应为 dict：%r" % (state, item))
            assert isinstance(item.get("kind"), str) and item["kind"], (
                "%s：required_actions 每条必须有非空 kind：%r" % (state, item))


def test_upstream_downstream_are_card_scoped(card_factory, loop_cli):
    """upstream/downstream 是卡内相对产物，**不能**泄露宿主绝对路径（换机即失效）。"""
    for state in ("analyze", "direction", "implement", "runnable"):
        card = card_factory(state)
        _, plan = _next(card, loop_cli)
        for key in ("upstream", "downstream"):
            for item in plan.get(key) or []:
                assert isinstance(item, str) and item
                assert not item.startswith("/"), (
                    "%s 的 %s 出现绝对路径（不可移植）：%r" % (state, key, item))
