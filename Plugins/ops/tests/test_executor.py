#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-E 验收：统一执行器契约（``Plugins/ops/pipeline/executor.py``）。

本文件锁六件事（缺一件，executor 就退化成「随手拼个命令字符串」）：

1. **validate**：``task_spec.upstream`` 不在 ``bb.evidence`` → ``blocked`` 非空，
   每条带非空 ``rule_id / how_to_satisfy / retry_hint``；缺多个按声明顺序报；
2. **三种 dispatch**：``agent`` 出 prompt（renderer 优先 / instrument+command 回退）、
   ``mcp`` 出 ``tool``（id + mcp_name + args 模板）且 **command 必须为空**、
   ``auto`` 出 command 模板 + 未渲染占位提示；未知 executor 必须抛错（不猜）；
3. **不依赖未合入分支**：fake ``TaskSpec``（SimpleNamespace）+ 真
   ``contracts.ArtifactKind/ArtifactRef``；默认派发方式与 P5-A 12 个
   ``task.py`` 的 ``Executor`` 声明逐条一致（``wip/p5-task-model`` @80321b4）；
4. **record_result**：downstream 齐全/缺失/多出、blocked 计划永不 ok、空 path 不算产出；
5. **纯函数**：调用前后 bb/task_spec 不变；无 I/O、无 print、无子进程、不改入参；
6. **契约可序列化**：``to_json`` JSON 往返；blocked 条目字段齐全。

测试**不跑 GPU/真臂**，也不 import ``task_registry`` / ``decision`` / ``render``
（那些分支未合入 main；本文件只用 fake 对象对齐字段）。
"""
from __future__ import annotations

import ast
import builtins
import copy
import io
import json
import os
import pathlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import contracts as C  # noqa: E402
from pipeline import executor as E  # noqa: E402

SHA = "a" * 64
_MISSING = object()


# ---------------------------------------------------------------------------
# fake 构造（字段与 P5-A task_registry.TaskSpec 逐字对齐）
# ---------------------------------------------------------------------------


def _ref(kind: C.ArtifactKind, path: str = "card/build/ship.so") -> C.ArtifactRef:
    return C.ArtifactRef(
        kind=kind,
        path=path,
        sha256=SHA,
        ts="20261206T120000",
        producer="test_tool",
    )


def _instrument(**over):
    values = {
        "objective": "按 plan 落地最小改动并自证 ISA 期望",
        "steps": ("derive_hip_plan 得 tile 预算", "写 impl 并注册 variant", "build 后 isa_probe 对账"),
        "acceptance": ("可编译", "ISA 期望满足（v_mmac>=1）"),
        "prohibited": ("绕门", "造假数字", "整层重写"),
        "output_contract": "IMPL_CODE + BUILD + ISA_SIDECAR",
    }
    values.update(over)
    return SimpleNamespace(**values)


def _spec(executor="agent", **over):
    """构造一条 fake TaskSpec（默认 implement/agent；executor=_MISSING 表示旧契约无该字段）。"""
    spec = SimpleNamespace(
        task_type="implement",
        phase="implement",
        purpose="按 plan 落地最小改动实现，注册 variant，并自证 ISA 期望",
        upstream=(C.ArtifactKind.ROUTE_DECISION, C.ArtifactKind.PLAN),
        downstream=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD),
        tools=(),
        gate="s4_implement_gate",
        hook_gates=("_tool_gate", "_perf_evidence_gate"),
        command="写 impl/注册 variant → `bash kernels/build.sh` → `loop.py run <tag>`",
        fallback=C.Fallback(retry_max=2, mark_refuted=True),
        retryable=True,
        instrument=_instrument(),
        prompt_addendum="Plugins/ops/prompts/tasks/implement.md",
        executor=None,
    )
    for name, value in over.items():
        setattr(spec, name, value)
    if executor is _MISSING:
        del spec.executor
    elif executor is not None:
        spec.executor = executor
    return spec


def _bb(*kinds):
    return SimpleNamespace(evidence={kind: _ref(kind) for kind in kinds})


def _implement_bb():
    return _bb(C.ArtifactKind.ROUTE_DECISION, C.ArtifactKind.PLAN)


# ---------------------------------------------------------------------------
# 1) validate：upstream ⊆ bb.evidence
# ---------------------------------------------------------------------------


def test_upstream_missing_is_blocked_with_actionable_problem():
    spec = _spec(upstream=(C.ArtifactKind.ROUTE_DECISION, C.ArtifactKind.PLAN))
    bb = _bb(C.ArtifactKind.ROUTE_DECISION)  # 缺 PLAN

    plan = E.plan_execution(bb, spec)

    assert plan.kind == "agent"
    assert plan.executable is False
    assert len(plan.blocked) == 1
    problem = plan.blocked[0]
    # FIX4 P0-1/P1-9：rule_id 与 decision 完全一致（upstream.<签名谓词>），
    # route_decision 与 plan 映射同一谓词 has_pending_candidates ⇒ 只报一条。
    assert problem.rule_id == "upstream.has_pending_candidates"
    assert problem.severity == "block"
    assert problem.threshold.strip()
    assert problem.current.strip()
    assert problem.how_to_satisfy.strip()
    assert problem.retry_hint.strip()
    assert problem.retryable is True
    assert "候选" in problem.how_to_satisfy
    # 对外五字段（P4-C 契约）：to_dict 只输出这五个键
    assert tuple(problem.to_dict()) == C.GATE_PROBLEM_FIELDS


def test_upstream_missing_reports_each_kind_in_declared_order():
    # 两个 kind 映射**不同**谓词时才各报一条（同谓词去重，见上一条用例）
    spec = _spec(upstream=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.PLAN))

    plan = E.plan_execution(SimpleNamespace(evidence={}), spec)

    assert [problem.rule_id for problem in plan.blocked] == [
        "upstream.has_impl",
        "upstream.has_pending_candidates",
    ]


def test_upstream_present_is_not_blocked():
    plan = E.plan_execution(_implement_bb(), _spec())
    assert plan.executable is True
    assert plan.blocked == ()


def test_evidence_form_does_not_change_upstream_verdict():
    evidence = {
        C.ArtifactKind.ROUTE_DECISION: _ref(C.ArtifactKind.ROUTE_DECISION),
        C.ArtifactKind.PLAN: _ref(C.ArtifactKind.PLAN),
    }
    spec = _spec()
    for bb in (
        SimpleNamespace(evidence=dict(evidence)),
        {"evidence": dict(evidence), "iteration": 1},
        dict(evidence),  # 便捷：直接把证据表当 bb（已文档化）
    ):
        assert E.plan_execution(bb, spec).executable is True


def test_evidence_value_none_counts_as_missing():
    bb = SimpleNamespace(
        evidence={
            C.ArtifactKind.ROUTE_DECISION: None,
            C.ArtifactKind.PLAN: _ref(C.ArtifactKind.PLAN),
        }
    )
    plan = E.plan_execution(bb, _spec())
    assert [problem.rule_id for problem in plan.blocked] == [
        "upstream.has_pending_candidates"
    ]


# ---------------------------------------------------------------------------
# 2) dispatch：agent
# ---------------------------------------------------------------------------


def test_agent_plan_fields():
    plan = E.plan_execution(_implement_bb(), _spec())

    assert plan.kind == "agent"
    assert plan.task_type == "implement"
    assert plan.phase == "implement"
    assert plan.gate == "s4_implement_gate"
    assert plan.hook_gates == ("_tool_gate", "_perf_evidence_gate")
    assert plan.command == "写 impl/注册 variant → `bash kernels/build.sh` → `loop.py run <tag>`"
    assert plan.tool is None
    assert plan.expected_downstream == ("impl_code", "build")
    assert plan.retryable is True
    # 回退 prompt：instrument 五段 + command 都在
    assert "本步任务：implement" in plan.prompt
    assert "目标：" in plan.prompt
    assert "步骤：" in plan.prompt
    assert "验收：" in plan.prompt
    assert "禁止：" in plan.prompt
    assert "输出契约：" in plan.prompt
    assert plan.command in plan.prompt
    assert plan.notes.count("prompt_source=instrument_fallback") == 1
    assert any(note.startswith("requires_agent_execution") for note in plan.notes)


def test_agent_plan_uses_injected_renderer():
    calls = []

    def renderer(bb, task_spec):
        calls.append((bb, task_spec))
        return "## 本步任务：implement\n（P5-C render_task_card 渲染结果）"

    bb = _implement_bb()
    spec = _spec()
    plan = E.plan_execution(bb, spec, renderer=renderer)

    assert plan.prompt.startswith("## 本步任务：implement")
    assert plan.prompt == "## 本步任务：implement\n（P5-C render_task_card 渲染结果）"
    assert len(calls) == 1
    assert calls[0][0] is bb and calls[0][1] is spec
    assert "prompt_source=renderer" in plan.notes


def test_agent_renderer_must_return_str():
    with pytest.raises(E.ExecutorError):
        E.plan_execution(_implement_bb(), _spec(), renderer=lambda bb, spec: 42)


def test_agent_without_any_instruction_is_blocked():
    spec = _spec(instrument=None, command="", prompt_addendum=None)
    plan = E.plan_execution(_implement_bb(), spec)

    assert plan.executable is False
    assert [problem.rule_id for problem in plan.blocked] == ["executor.agent.no_prompt"]
    assert plan.prompt == ""
    assert plan.blocked[0].how_to_satisfy.strip()
    assert plan.blocked[0].retry_hint.strip()


def test_agent_plan_keeps_prompt_addendum_as_note_not_read():
    plan = E.plan_execution(_implement_bb(), _spec())
    assert "prompt_addendum=Plugins/ops/prompts/tasks/implement.md" in plan.notes


# ---------------------------------------------------------------------------
# 2) dispatch：mcp
# ---------------------------------------------------------------------------


def _isa_spec(**over):
    values = dict(
        task_type="isa",
        phase="implement",
        upstream=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD),
        downstream=(C.ArtifactKind.ISA, C.ArtifactKind.ISA_SIDECAR),
        tools=(SimpleNamespace(tool="isa_probe", collects=C.ArtifactKind.ISA, required=True),),
        gate="s4_implement_gate",
        command="MCP `isa_probe(so_path, kernel)`",
        executor="mcp",
        instrument=_instrument(objective="证明声明的指令真的出现"),
    )
    values.update(over)
    return _spec(**{k: v for k, v in values.items() if k != "task_type"}, task_type=values["task_type"])


def test_mcp_plan_fields_with_tool_registry():
    bb = _bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD)
    spec = _isa_spec()
    tools = [SimpleNamespace(id="isa_probe", mcp_name="isa_probe")]

    plan = E.plan_execution(bb, spec, tools=tools)

    assert plan.kind == "mcp"
    assert plan.prompt == ""
    assert plan.command == ""  # MCP 说明不是子进程命令
    assert plan.tool is not None
    assert plan.tool.tool == "isa_probe"
    assert plan.tool.id == "isa_probe"
    assert plan.tool.mcp_name == "isa_probe"
    assert plan.tool.collects == "isa"
    assert set(plan.tool.args) == {"so_path", "kernel", "expect"}
    assert plan.expected_downstream == ("isa", "isa_sidecar")
    assert any(note.startswith("mcp_call_not_made") for note in plan.notes)
    assert any(note.startswith("spec_command") for note in plan.notes)


def test_mcp_plan_without_tool_registry_notes_unresolved_mcp_name():
    plan = E.plan_execution(
        _bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD), _isa_spec(), tools=None
    )
    assert plan.tool is not None
    assert plan.tool.mcp_name == ""
    assert any(note.startswith("mcp_name_unresolved") for note in plan.notes)


def test_mcp_plan_without_tool_binding_is_blocked():
    spec = _isa_spec(tools=())
    plan = E.plan_execution(_bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD), spec)

    assert plan.kind == "mcp"
    assert plan.tool is None
    assert [problem.rule_id for problem in plan.blocked] == ["executor.mcp.no_tool"]
    assert plan.blocked[0].how_to_satisfy.strip()


# ---------------------------------------------------------------------------
# 2) dispatch：auto
# ---------------------------------------------------------------------------


def _ab_test_spec(**over):
    values = dict(
        task_type="ab_test",
        phase="verify",
        upstream=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.PLAN),
        downstream=(C.ArtifactKind.RECEIPTS, C.ArtifactKind.BENCH, C.ArtifactKind.VERDICT),
        tools=(SimpleNamespace(tool="compare_bench", collects=C.ArtifactKind.BENCH, required=True),),
        gate="s5_verify_gate",
        command="python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}",
        executor="auto",
        instrument=_instrument(objective="用引擎口径测出可 claim 的数字"),
    )
    values.update(over)
    return _spec(**{k: v for k, v in values.items() if k != "task_type"}, task_type=values["task_type"])


def test_auto_plan_fields_and_placeholders_note():
    plan = E.plan_execution(_implement_bb(), _ab_test_spec())

    assert plan.kind == "auto"
    assert plan.prompt == ""
    assert plan.tool is None
    assert plan.command == "python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}"
    assert plan.expected_downstream == ("receipts", "bench", "verdict")
    assert any(note.startswith("subprocess_plan_only") for note in plan.notes)
    assert any("{card}" in note and "{tag}" in note for note in plan.notes)


def test_auto_plan_without_command_is_blocked():
    bb = _bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.PLAN)
    plan = E.plan_execution(bb, _ab_test_spec(command=""))
    assert plan.kind == "auto"
    assert [problem.rule_id for problem in plan.blocked] == ["executor.auto.no_command"]
    assert plan.blocked[0].retry_hint.strip()


# ---------------------------------------------------------------------------
# executor 取值 / 默认派发方式（对齐 P5-A）
# ---------------------------------------------------------------------------


class _FakeEnum:
    """模拟 P5-A ``task_registry.Executor``（str Enum）在鸭子类型下的形态。"""

    def __init__(self, value):
        self.value = value


def test_executor_accepts_enum_like_value():
    plan = E.plan_execution(
        _bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD),
        _isa_spec(executor=_FakeEnum("mcp")),
    )
    assert plan.kind == "mcp"


def test_unknown_executor_raises_instead_of_guessing():
    with pytest.raises(E.ExecutorError):
        E.plan_execution(_implement_bb(), _spec(executor="shell"))


@pytest.mark.parametrize(
    "task_type,expected",
    [
        ("card", "auto"),
        ("analyze", "auto"),
        ("direction", "agent"),
        ("implement", "agent"),
        ("ab_test", "auto"),
        ("ablate", "auto"),
        ("isa", "mcp"),
        ("paired", "auto"),
        ("claim", "auto"),
        ("promote", "auto"),
        ("deliver", "auto"),
        ("sediment", "mcp"),
    ],
)
def test_default_executor_matches_p5a_declarations(task_type, expected):
    """P5-A 12 个 task.py 的 Executor 默认值（base wip/p5-task-model @80321b4）。"""
    tool = SimpleNamespace(tool="isa_probe", collects=C.ArtifactKind.ISA, required=True)
    spec = _spec(
        executor=_MISSING,
        task_type=task_type,
        command="python3 -I x.py -C <card>",
        tools=(tool,),
        upstream=(),
        downstream=(),
    )
    plan = E.plan_execution(SimpleNamespace(evidence={}), spec)

    assert plan.kind == expected
    assert any(note.startswith("executor_inferred=%s" % expected) for note in plan.notes)


def test_task_spec_can_be_task_type_string_with_injected_tasks():
    spec = _spec()
    bb = _implement_bb()
    for tasks in ([spec], {"implement": spec}):
        plan = E.plan_execution(bb, "implement", tasks=tasks)
        assert plan.task_type == "implement"
        assert plan.executable is True


def test_unknown_task_type_raises():
    with pytest.raises(E.ExecutorError):
        E.plan_execution(SimpleNamespace(evidence={}), "nope", tasks={})


def test_null_or_malformed_task_spec_raises():
    with pytest.raises(E.ExecutorError):
        E.plan_execution(SimpleNamespace(evidence={}), None)
    with pytest.raises(E.ExecutorError):
        E.plan_execution(SimpleNamespace(evidence={}), SimpleNamespace(executor="agent"))


# ---------------------------------------------------------------------------
# 3) to_json 契约
# ---------------------------------------------------------------------------


def test_plan_to_json_is_json_serializable_with_stable_keys():
    plan = E.plan_execution(_implement_bb(), _spec())
    payload = plan.to_json()

    text = json.dumps(payload)  # 必须能序列化
    assert isinstance(text, str)
    assert payload["policy_id"] == E.POLICY_ID
    assert payload["kind"] == "agent"
    assert payload["executable"] is True
    for key in (
        "task_type",
        "phase",
        "gate",
        "hook_gates",
        "prompt",
        "command",
        "tool",
        "expected_downstream",
        "blocked",
        "notes",
    ):
        assert key in payload


def test_blocked_plan_to_json_carries_actionable_fields():
    """FIX4 P0-2：blocked JSON = P4-C 五字段（severity/message 是内部字段不进 JSON）。"""
    plan = E.plan_execution(SimpleNamespace(evidence={}), _spec())
    payload = plan.to_json()
    assert payload["executable"] is False
    problem = payload["blocked"][0]
    assert tuple(problem) == C.GATE_PROBLEM_FIELDS
    for key in C.GATE_PROBLEM_FIELDS:
        assert problem[key], (key, problem)
    assert "severity" not in problem and "message" not in problem


def test_mcp_plan_to_json_tool_shape():
    plan = E.plan_execution(
        _bb(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD),
        _isa_spec(),
        tools={"isa_probe": SimpleNamespace(id="isa_probe", mcp_name="isa_probe")},
    )
    payload = plan.to_json()
    assert payload["tool"]["tool"] == "isa_probe"
    assert payload["tool"]["mcp_name"] == "isa_probe"
    assert "args" in payload["tool"]
    json.dumps(payload)


# ---------------------------------------------------------------------------
# 4) record_result：downstream 判定
# ---------------------------------------------------------------------------


def test_record_result_all_downstream_present_is_ok():
    plan = E.plan_execution(_implement_bb(), _spec())
    artifacts = {C.ArtifactKind.IMPL_CODE: _ref(C.ArtifactKind.IMPL_CODE), "build": _ref(C.ArtifactKind.BUILD)}

    result = E.record_result(plan, artifacts)

    assert result.ok is True
    assert result.produced == ("impl_code", "build")
    assert result.missing == ()
    assert result.unexpected == ()
    assert result.kind == "agent"


def test_record_result_missing_downstream_is_not_ok():
    plan = E.plan_execution(_implement_bb(), _spec())
    result = E.record_result(plan, ["impl_code"])

    assert result.ok is False
    assert result.produced == ("impl_code",)
    assert result.missing == ("build",)


def test_record_result_blocked_plan_never_ok():
    plan = E.plan_execution(SimpleNamespace(evidence={}), _spec())  # blocked
    artifacts = {C.ArtifactKind.IMPL_CODE: _ref(C.ArtifactKind.IMPL_CODE), C.ArtifactKind.BUILD: True}

    result = E.record_result(plan, artifacts)

    assert result.ok is False
    assert result.blocked == plan.blocked
    assert result.missing == ()
    assert any(note.startswith("plan_blocked_not_executable") for note in result.notes)


def test_record_result_unexpected_artifact_is_note_not_failure():
    plan = E.plan_execution(_implement_bb(), _spec())
    result = E.record_result(
        plan, ["impl_code", "build", "isa"]
    )
    assert result.ok is True
    assert result.unexpected == ("isa",)
    assert any(note.startswith("unexpected_artifacts=isa") for note in result.notes)


def test_record_result_empty_path_artifact_counts_as_missing():
    plan = E.plan_execution(_implement_bb(), _spec())
    empty = C.ArtifactRef(kind=C.ArtifactKind.IMPL_CODE, path="")
    result = E.record_result(plan, [empty, C.ArtifactRef(kind=C.ArtifactKind.BUILD, path="ok")])

    assert result.ok is False
    assert result.missing == ("impl_code",)


def test_record_result_requires_execution_plan():
    with pytest.raises(E.ExecutorError):
        E.record_result({"kind": "agent"}, [])


def test_record_result_to_json_roundtrip():
    plan = E.plan_execution(_implement_bb(), _spec())
    result = E.record_result(plan, {"impl_code": "out/impl.py"})
    payload = result.to_json()
    assert payload["kind"] == "agent"
    assert payload["ok"] is False
    assert payload["missing"] == ["build"]
    json.dumps(payload)


# ---------------------------------------------------------------------------
# 5) 纯函数：不改入参 / 无 I/O / 无 print / 不执行
# ---------------------------------------------------------------------------


def test_plan_and_record_do_not_mutate_inputs():
    bb = _implement_bb()
    spec = _spec(tools=(SimpleNamespace(tool="isa_probe", collects=C.ArtifactKind.ISA),))
    artifacts = {C.ArtifactKind.IMPL_CODE: _ref(C.ArtifactKind.IMPL_CODE)}

    bb_before = copy.deepcopy(bb)
    spec_before = copy.deepcopy(spec)
    artifacts_before = copy.deepcopy(artifacts)

    plan = E.plan_execution(bb, spec)
    E.record_result(plan, artifacts)

    assert bb == bb_before
    assert spec == spec_before
    assert artifacts == artifacts_before


def test_plan_and_record_do_no_io_and_no_print(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise AssertionError("executor 不许做 I/O / print / 起子进程")

    for name in ("print", "open", "exec", "eval", "input"):
        monkeypatch.setattr(builtins, name, _boom)
    monkeypatch.setattr(io, "open", _boom)
    monkeypatch.setattr(pathlib.Path, "read_text", _boom)
    monkeypatch.setattr(pathlib.Path, "write_text", _boom)
    monkeypatch.setattr(pathlib.Path, "open", _boom)
    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(subprocess, "Popen", _boom)
    monkeypatch.setattr(os, "system", _boom)

    bb = _implement_bb()
    plan = E.plan_execution(bb, _spec())
    result = E.record_result(plan, {"impl_code": "x", "build": "y"})

    assert plan.kind == "agent"
    assert result.ok is True


def test_module_static_contract_has_no_side_effect_imports():
    """源码级护栏：executor 只 import 标准库纯模块 + pipeline.contracts。

    禁止 os/sys/subprocess/pathlib/io/...（I/O 与执行），也禁止 import 未合入
    main 的 P5 分支模块（task_registry/decision/render）。
    """
    source_path = OPS / "pipeline" / "executor.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden = {
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "shutil",
        "io",
        "socket",
        "urllib",
        "requests",
        "tempfile",
        "task_registry",
        "decision",
        "render",
    }
    # FIX4：executor 允许 import 三个**纯契约**兄弟模块（无 I/O、无引擎依赖）：
    #   contracts（GateProblem/ArtifactKind）、producers（生产者映射/upstream 判据）、
    #   rules（rule_id 目录）、command（命令渲染，纯字符串函数）。
    allowed_siblings = {"contracts", "producers", "rules", "command"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # 只允许相对导入纯契约兄弟模块（见 allowed_siblings）
                names = [alias.name for alias in node.names]
                assert (node.module or "") in allowed_siblings | {""}, node.module
                assert all(name in allowed_siblings for name in names), names
            else:
                root = (node.module or "").split(".")[0]
                assert root not in forbidden, node.module

    forbidden_calls = {"print", "open", "exec", "eval", "input", "compile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, node.func.id


# ---------------------------------------------------------------------------
# 6) Executor 门面
# ---------------------------------------------------------------------------


def test_executor_runner_class_delegates_plan_and_record():
    runner = E.Executor(renderer=lambda bb, spec: "## 任务卡（fake renderer）")
    plan = runner.plan(_implement_bb(), _spec())

    assert plan.kind == "agent"
    assert plan.prompt == "## 任务卡（fake renderer）"
    result = runner.record(plan, ["impl_code", "build"])
    assert result.ok is True


def test_blocked_plan_is_not_executable_and_notes_say_do_not_bypass():
    plan = E.plan_execution(SimpleNamespace(evidence={}), _spec())
    assert plan.executable is False
    assert any("blocked_plan_not_executable" in note for note in plan.notes)
