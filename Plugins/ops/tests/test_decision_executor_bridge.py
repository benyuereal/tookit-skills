#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T2（R1 测试缺口 2）：Decision → executor 端到端契约（组合层桥接）。

## 防什么（R1 P0-2）

``Decision.task`` 是**最小契约**（9 字段），没有 executor/tools/gate/hook/instrument；
直接喂 ``executor.plan_execution`` 会：丢显式 executor（退化成推断）、prompt 只走
instrument 回退（197 字符 vs 625 字符）、isa/sediment 因 tools=() 必 mcp.no_tool。
P5-F 的组合层用 ``_resolve_spec`` 补了这条缝，但当时没有测试锁定「桥得住」。

本文件锁定：
1. ``Decision.task`` 确实缺这些字段（设计 §2.1 图与实现的差异被显式记录）；
2. 组合层解析出的 ``TaskSpec`` 是注册表原对象（不是 duck 兜底）；
3. 12 类 task 的 mode/prompt/command/tool 与 ``TaskSpec.executor`` 一致；
4. isa/sediment 的 mcp 派发拿到真 tool；implement/direction 的 agent prompt 是
   完整任务卡（含第 4 节），不是 instrument 回退短文本。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_compose import CHAIN_CASES, _make_bb  # noqa: E402  （复用 T 数据，不重写判据）

from pipeline import compose as CP  # noqa: E402
from pipeline import executor as EX  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402


def test_decision_task_is_minimal_and_must_be_resolved():
    """记录的契约断层：Decision.task 没有 executor/tools/instrument/gate/hook。"""
    result = CP.plan_next(_make_bb(has_spec=True, has_roofline=True))
    task = result.decision.task
    for missing in ("executor", "tools", "instrument", "hook_gates", "fallback"):
        assert not hasattr(task, missing), (
            "Decision.task 出现了 %s：若 P5-A TaskSpec 已合并进来，请同步更新本节"
            "（T2 记录的是 P0-2 的「最小契约」事实）" % missing
        )
    # 但组合层必须解析到完整 TaskSpec
    assert isinstance(result.task_spec, TR.TaskSpec)
    assert "task_spec_fallback" not in " ".join(result.notes)


def test_twelve_tasks_bridge_decision_to_executor():
    """12 类 task：decision → TaskSpec → ExecutionPlan 全链路一致。"""
    assert {case[0] for case in CHAIN_CASES} == {task.value for task in TR.TaskType}
    for task, flags, _kind in CHAIN_CASES:
        result = CP.plan_next(_make_bb(**flags))
        spec = TR.TASKS[TR.TaskType(task)]
        plan = result.execution

        assert result.decision.task_type == task
        assert result.task_spec is spec
        assert plan.task_type == task
        assert plan.kind == spec.executor.value
        assert plan.expected_downstream == tuple(kind.value for kind in spec.downstream)
        assert plan.gate == spec.gate
        assert plan.hook_gates == tuple(spec.hook_gates)

        # 不再是「推断 executor / instrument 回退」
        assert "executor_inferred" not in " ".join(plan.notes)
        assert "prompt_source=instrument_fallback" not in " ".join(plan.notes)


def test_mcp_tasks_get_tools_and_no_subprocess_command():
    """isa/sediment（mcp）：拿到真 tool；command 恒空（MCP 说明语不进子进程位）。"""
    cases = ((TR.TaskType.ISA, "isa_probe", "isa"),
             (TR.TaskType.SEDIMENT, "distill_knowledge", "sediment"))
    for task_type, tool_id, _collects in cases:
        flags = dict(
            has_spec=True,
            has_roofline=True,
            has_pending_candidates=True,
            cand_isa_expect=True,
            has_impl=True,
            has_records=True,
            has_verdict=True,
            has_champion=True,
            has_baseline=True,
        )
        result = CP.plan_next(_make_bb(**flags))
        # 该状态可能路由到别的 task；直接对 TaskSpec 走 executor 验证 mcp 桥接
        spec = TR.TASKS[task_type]
        plan = EX.plan_execution(result, spec, tasks=TR.TASKS)
        assert plan.kind == EX.KIND_MCP
        assert plan.tool is not None and plan.tool.tool == tool_id
        assert plan.command == "", "mcp 的 command 不能当子进程命令"
        assert any(note.startswith("mcp_call_not_made") for note in plan.notes)
        assert any("仅说明，不执行" in note for note in plan.notes)


def test_agent_prompt_is_full_task_card_not_fallback():
    """implement/direction（agent）：prompt 是 P5-C 完整任务卡（不是短回退文本）。"""
    result = CP.plan_next(
        _make_bb(has_spec=True, has_roofline=True, has_pending_candidates=True)
    )
    assert result.decision.task_type == "implement"
    assert result.execution.kind == EX.KIND_AGENT
    # ① 整轮 prompt 是 P5-C 四段结构（renderer 生效）
    assert "## 4. 任务卡" in result.prompt, "整轮 prompt 必须带任务卡（P5-C renderer）"
    assert result.prompt_lines <= CP.MAX_PROMPT_LINES
    # ② executor 的 agent prompt 是完整任务卡（不是 instrument 短回退）
    prompt = result.execution.prompt
    assert "### 本步任务：implement" in prompt
    assert len(prompt) > 300, "agent prompt 不能退化成 instrument 短文本：%d" % len(prompt)
    assert any(note.startswith("requires_agent_execution") for note in result.execution.notes)
    assert any(note.startswith("spec_command_is_guidance") for note in result.execution.notes)
