#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T10（R1 测试缺口 10）：约束/文档一致性门禁（双真源漂移即红）。

## 防什么（R1 P0-6 / P1-6 / P2-1）

- ``DEFAULT_TASKS``（P5-B 兜底表）与真实 ``TASKS``（P5-A task.py）漂移 5/12，
  接线忘传 ``tasks=`` 就静默用旧表；
- 设计文档说 ``ToolSpec.tasks`` 已替代 stages，实现仍是 stages（P1-6 文档漂移）；
- 用例数/字段数文档与实现不符（P2-1）。

FIX4 把两表对齐；本文件做**双向门禁**：任何一边改了字段/命令而另一边没跟上就红。
文档漂移类（P1-6/P2-1）本轨不改文档语义，只在 REVIEW-FIXES 登记；这里锁**代码
事实**（registry 仍是 stages、没有 tasks 字段），避免「以为改了」。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _fix4_helpers import D, load_tool_registry  # noqa: E402

from pipeline import command as CMD  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import producers as PROD  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402
# 按路径加载，不 `from tools import registry`（scripts/tools 同名抢占，见 helper）
TOOL_REG = load_tool_registry()  # noqa: E402


def test_default_tasks_match_real_taskspecs_field_by_field():
    """P0-6：两张 12 类 task 表逐字段一致（upstream/downstream/command/purpose/phase）。"""
    assert set(D.DEFAULT_TASKS) == set(D.CANONICAL_TASKS)
    assert {task.value for task in TR.TaskType} == set(D.CANONICAL_TASKS)
    problems: list[str] = []
    for task_type, default in D.DEFAULT_TASKS.items():
        spec = TR.TASKS[TR.TaskType(task_type)]
        checks = {
            "upstream": (default.upstream, spec.upstream),
            "downstream": (default.downstream, spec.downstream),
            "command": (default.command, spec.command),
            "purpose": (default.purpose, spec.purpose),
            "phase": (default.phase, spec.phase.value),
        }
        for name, (left, right) in checks.items():
            if left != right:
                problems.append("%s.%s: DEFAULT=%r TASKS=%r" % (task_type, name, left, right))
    assert not problems, ("DEFAULT_TASKS 与真实 TASKS 漂移（P0-6）：\n" + "\n".join(problems))


def test_task_phase_table_matches_registry_phases():
    for task_type, phase in D.TASK_PHASES.items():
        assert TR.TASKS[TR.TaskType(task_type)].phase.value == phase, task_type


def test_command_templates_are_single_placeholder_dialect():
    """12 条 command 全部 {name} 单花括号；没有尖括号占位（P0-4）。"""
    for task in TR.TASKS.values():
        assert CMD.validate_template(task.command) == [], (
            task.task_type.value, CMD.validate_template(task.command))
    # DEFAULT_TASKS 的命令同样是渲染过的同一份（不许两套模板）
    for default in D.DEFAULT_TASKS.values():
        assert CMD.validate_template(default.command) == []


def test_tool_registry_still_uses_stages_not_tasks():
    """P1-6 文档漂移锁：registry 实际字段是 ``stages``；没有 ``tasks``。

    若将来实现 ``ToolSpec.tasks``，本测试会红 —— 那时请同步更新设计文档 §3.5
    并把本断言改成「双向一致」。
    """
    assert TOOL_REG.SPECS, "tools registry 为空"
    for spec in TOOL_REG.SPECS:
        assert hasattr(spec, "stages"), spec.id
        assert not hasattr(spec, "tasks"), (
            "registry 出现了 tasks 字段（设计 §3.5 声称的迁移已发生？"
            "请更新设计文档并改本测试）"
        )
        if not spec.meta:  # meta 工具（toolbox_list/engine_status）不属于流水线 stage
            assert spec.stages, "工具必须归属至少一个 stage：%s" % spec.id
    # 文档漂移事实显式记录（P2-1 未在本轨修文档语义）
    assert C.ToolSpec(stages=(C.StageId.S4_IMPLEMENT,), collects="impl_code",
                      mcp_name="x", id="x", prompt="p").validate() == []


def test_artifact_kind_and_producers_are_the_single_source():
    """ArtifactKind 24 值；生产者表/签名谓词/task upstream 都指向同一份定义。"""
    assert len(C.ArtifactKind) == 24
    assert set(PROD.PRODUCERS) == set(C.ArtifactKind)
    assert set(PROD.ARTIFACT_PREDICATE) == set(C.ArtifactKind)
    for task in TR.TASKS.values():
        for kind in task.upstream + task.downstream:
            assert isinstance(kind, C.ArtifactKind)
            PROD.predicate_for(kind)


def test_case_and_field_counts_are_stable():
    """可测数字基线（文档 P2-1 漂移的机器版）：变了必须显式改这里并同步文档。"""
    assert len(D.CANONICAL_TASKS) == 12
    assert len(D.SIGNATURE_FIELDS) == 11
    assert len(C.GATE_PROBLEM_FIELDS) == 5
    assert len(TR.TASKS) == 12
