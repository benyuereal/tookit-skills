from __future__ import annotations

import pytest

_LIFECYCLE = ["card", "analyze", "direction", "implement", "ab_test"]

_ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

_RC0_ACTIONS = ("run", "baseline", "implement", "explore")

def _next(card, loop_cli):
    return loop_cli.json(card, "next", "--json")

def _assert_rc_contract(action, rc):
    expect = 0 if action in _RC0_ACTIONS else 1
    assert rc == expect, (
        "next 的 rc 契约不符：action=%r 应 rc=%d（实际 %r）—— "
        "见 loop_views.py::cmd_next 尾部 return" % (action, expect, rc))

@pytest.mark.parametrize("state,expected_type,expected_action", [
    ("bootstrap", "card", "card"),
    ("analyze", "analyze", "analyze"),
    ("direction", "direction", "explore"),
    ("implement", "implement", "implement"),
    ("runnable", "ab_test", "run"),
])
def test_state_signature_routes_lifecycle(card_factory, loop_cli, state,
                                          expected_type, expected_action):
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

def test_card_state_blocked_explainable(card_factory, loop_cli):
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
    card = card_factory("blocked")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "analyze"
    assert rc == 1, "分析层被 blocked 时 rc 应为 1（不可执行下一步）"
    blocked = plan.get("blocked_by") or []
    assert blocked, "roofline 不可消费时 blocked_by 必须非空"
    joined = "\n".join(blocked)
    assert "roofline" in joined or "layer" in joined, (
        "blocked_by 应点名 roofline/layer 不可用：%r" % (blocked,))
    assert plan["reason"].strip()
    assert "layer" in plan["reason"] or "分析" in plan["reason"], \
        "analyze 的 reason 没解释清楚：%r" % plan["reason"]

def test_implement_state_manual_steps_explainable(card_factory, loop_cli):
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
    card = card_factory("direction")
    rc, plan = _next(card, loop_cli)
    assert plan["task_type"] == "direction"
    assert rc == 0
    assert plan["blocked_by"] == []
    cmd = plan["cmd"]
    assert cmd.startswith("python3 "), "direction 的 cmd 不是可执行命令：%r" % cmd
    assert "explore.py" in cmd, "direction 的 cmd 应调用出题器 explore.py：%r" % cmd
    assert card.name in cmd, "cmd 里应带真实卡路径（复制即跑）：%r" % cmd

def test_required_actions_contract(card_factory, loop_cli):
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
    for state in ("analyze", "direction", "implement", "runnable"):
        card = card_factory(state)
        _, plan = _next(card, loop_cli)
        for key in ("upstream", "downstream"):
            for item in plan.get(key) or []:
                assert isinstance(item, str) and item
                assert not item.startswith("/"), (
                    "%s 的 %s 出现绝对路径（不可移植）：%r" % (state, key, item))

pytestmark = pytest.mark.integration
