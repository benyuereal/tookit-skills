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

def test_upstream_missing_is_blocked_with_actionable_problem():
    spec = _spec(upstream=(C.ArtifactKind.ROUTE_DECISION, C.ArtifactKind.PLAN))
    bb = _bb(C.ArtifactKind.ROUTE_DECISION)  # 缺 PLAN
    plan = E.plan_execution(bb, spec)
    assert plan.kind == "agent"
    assert plan.executable is False
    assert len(plan.blocked) == 1
    problem = plan.blocked[0]
    assert problem.rule_id == "upstream.has_pending_candidates"
    assert problem.severity == "block"
    assert problem.threshold.strip()
    assert problem.current.strip()
    assert problem.how_to_satisfy.strip()
    assert problem.retry_hint.strip()
    assert problem.retryable is True
    assert "候选" in problem.how_to_satisfy
    assert tuple(problem.to_dict()) == C.GATE_PROBLEM_FIELDS

def test_upstream_present_is_not_blocked():
    plan = E.plan_execution(_implement_bb(), _spec())
    assert plan.executable is True
    assert plan.blocked == ()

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
