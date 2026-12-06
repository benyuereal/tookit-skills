#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gates 验收：``pipeline/gates.py`` 的 7 个出口门（从 P2-B stage 机**只搬不改**）。

这个文件锁五件事（迁移前由 ``test_stage_registry.py`` 锁，stage 机删除后随门迁来）：

1. **gate id 全部可解析**：``GATES`` 七条、每条 ``evaluate_gate`` 返回合法
   ``GateResult``（ok/单行 reasons/back_edge 类型），结果 JSON 可往返。
2. **对得上真 hook 门**：``HOOK_GATE_HINTS`` 指到的 ``hooks/ops_gate.py`` 函数
   真实存在且 callable（接线桥不能断）。本文件只登记名字，不 import hooks。
3. **七条谓词的场景行为**：S0–S6 的放行/拒绝条件用合成 Blackboard 场景锁住，
   不依赖卡内数字（卡是活文档）。
4. **达标阈值单一来源**：``achieved_ratio_target()`` 必须从
   ``pipeline.stop_policy.THRESHOLDS`` 读（migration 不复制常量）。
5. **迁移边界**：gates 不 import engine；stage 机 API 不许复活
   （``pipeline.scheduler`` 不存在、``stage_registry`` 只是 re-export shim）。

纯函数断言不写卡的数字：真实卡只用来提供合法 Blackboard 基线。
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
HOOKS = OPS / "hooks"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import gates as G  # noqa: E402
from pipeline import shadow  # noqa: E402

#: 两张真实卡只用来给 gate 提供合法 Blackboard 基线（不写死卡内数字）。
REAL_CARDS = ("op-moe-layer-l1", "op-flash-mla")

#: gate id 的合法形态（沿用 contracts 口径）。
GATE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")

_BUILT: dict[str, BB.Blackboard] = {}


def _card(name: str) -> Path:
    return OPS / "skills" / name


def _bb(name: str = "op-moe-layer-l1") -> BB.Blackboard:
    """真实卡的合法 Blackboard（build 一次，模块内复用）。"""
    if name not in _BUILT:
        path = _card(name)
        if not (path / "roofline.json").is_file():
            pytest.skip("卡不完整：%s" % path)
        _BUILT[name] = shadow.build_blackboard(path)
    return _BUILT[name]


def _load_hook_gate():
    """按路径加载 ``hooks/ops_gate.py``（只读；仓库惯例，测试里也只读）。"""
    key = "_delstage_ops_gate"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(HOOKS / "ops_gate.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[key]
        raise
    return module


# ---------------------------------------------------------------------------
# 1. gate 可解析 + 结果合法
# ---------------------------------------------------------------------------
def test_gate_ids_are_legal_and_complete():
    assert set(G.GATES) == {
        "s0_intake_gate", "s1_profile_gate", "s2_route_gate", "s3_select_plan_gate",
        "s4_implement_gate", "s5_verify_gate", "s6_sediment_gate",
    }, "7 个 gate id 必须一个不少"
    for gate_id, fn in G.GATES.items():
        assert GATE_RE.match(gate_id), "gate id 形态非法：%r" % gate_id
        assert callable(fn), "%s 必须是可调用谓词" % gate_id


def test_every_gate_resolves_to_callable_predicate():
    bb = _bb()
    for gate_id in G.GATES:
        fn = G.GATES[gate_id]
        assert callable(fn), "%s 没有可调用谓词" % gate_id
        result = G.evaluate_gate(gate_id, bb)
        assert isinstance(result, G.GateResult)
        assert result.validate() == []
        assert result.reasons and all("\n" not in reason for reason in result.reasons)
        # 结果必须 JSON 可往返（要进报告）
        json.loads(json.dumps({
            "ok": result.ok, "reasons": list(result.reasons),
            "back_edge": None if result.back_edge is None else result.back_edge.value,
        }, ensure_ascii=False))


def test_unknown_gate_is_rejected_not_silently_passed():
    result = G.evaluate_gate("s9_no_such_gate", _bb())
    assert result.ok is False and "未注册" in result.reasons[0]


def test_gate_hints_point_to_real_hook_callables():
    """影子 gate 与 hooks/ops_gate.py 的真门必须同名可解析（接线桥）。"""
    assert set(G.HOOK_GATE_HINTS) == set(G.GATES), "每个 gate 都必须有真门映射"
    module = _load_hook_gate()
    for gate_id, hook_names in G.HOOK_GATE_HINTS.items():
        assert hook_names, "%s 没登记真门" % gate_id
        for name in hook_names:
            fn = getattr(module, name, None)
            assert callable(fn), "%s 指向的 hook 门不存在/不可调用：%s" % (gate_id, name)


# ---------------------------------------------------------------------------
# 2. 七条谓词的场景行为
# ---------------------------------------------------------------------------
def _replace_roofline(bb, **changes):
    assert bb.roofline is not None
    return dataclasses.replace(bb, roofline=dataclasses.replace(bb.roofline, **changes))


def test_gate_s0_scenarios():
    """S0 出口：卡面合法 + 有基线（收据或账本）。用合成场景，不依赖卡内数据。"""
    bb = _bb()
    # 去掉一切基线来源 → 必须拒（不拿「卡文件存在」冒充收据）
    bare = dataclasses.replace(bb, evidence={}, history=[])
    result = G.s0_intake_gate(bare)
    assert result.ok is False and "基线" in result.reasons[0]
    # 基线收据（baselines/base.json）→ 放行
    receipt = dataclasses.replace(bare, evidence={
        C.ArtifactKind.BASELINE_RECEIPT: C.ArtifactRef(
            kind=C.ArtifactKind.BASELINE_RECEIPT, path="baselines/base.json")})
    assert G.s0_intake_gate(receipt).ok is True, "基线收据可出 S0"
    # 首条账本记录 → 也可当基线
    ledger_only = dataclasses.replace(bare, history=[
        BB.TrialRef(tag="baseline-ref", decision="INCONCLUSIVE")])
    assert G.s0_intake_gate(ledger_only).ok is True, "首条账本记录也可当基线"


def test_gate_s1_scenarios():
    """S1 出口：三数可判 + 至少一类归因证据；分母 unknown 必须 fail-closed。"""
    bb = _bb()
    assert G.s1_profile_gate(bb).ok is True
    no_roof = dataclasses.replace(bb, roofline=None)
    assert G.s1_profile_gate(no_roof).ok is False
    unknown = _replace_roofline(bb, denominator_policy="unknown", achievable_tf=None)
    result = G.s1_profile_gate(unknown)
    assert result.ok is False and "分母" in result.reasons[0]
    no_evidence = dataclasses.replace(bb, evidence={})
    result = G.s1_profile_gate(no_evidence)
    assert result.ok is False and ("PMC" in result.reasons[0] or "归因" in result.reasons[0])


def _cand(status: str, cid: str = "cand-x", *, expect: str = "0.15ms"):
    """合成候选（只填 gate 用得到的字段；level 用 P2-A 的默认 unknown）。"""
    return BB.CandidateState(id=cid, direction="d", status=status, expect=expect)


def test_gate_s2_s3_s4_scenarios():
    """S2/S3/S4 出口：全部用合成候选/账本，不依赖卡内候选池状态。"""
    bb = _bb()
    no_cands = dataclasses.replace(bb, candidates=[])
    assert G.s2_route_gate(no_cands).ok is False
    assert G.s2_route_gate(dataclasses.replace(bb, candidates=[_cand("todo")])).ok is True
    assert G.s2_route_gate(dataclasses.replace(bb, candidates=[_cand("dead")])).ok is False

    assert G.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还没选中（doing）不该出 S3"
    assert G.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("doing")])).ok is True
    assert G.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("doing", expect="")])).ok is False, "缺 expect 不许出 S3"

    measured = [BB.TrialRef(tag="impl-a", decision="ACCEPTED", candidate_id="impl-a")]
    no_pending = dataclasses.replace(bb, candidates=[], history=measured)
    assert G.s4_implement_gate(no_pending).ok is True
    assert G.s4_implement_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还有 todo 候选不该出 S4"
    assert G.s4_implement_gate(dataclasses.replace(
        no_pending, history=[])).ok is False, "无实测记录不该出 S4"
    no_cid = dataclasses.replace(
        no_pending, history=[BB.TrialRef(tag="impl-a", decision="ACCEPTED")])
    result = G.s4_implement_gate(no_cid)
    assert result.ok is False and "candidate_id" in result.reasons[0]


def test_gate_s5_scenarios():
    """S5 出口：性能达标才放行；未达标/分母缺失都是 back_edge→S4（fail-closed）。"""
    bb = _bb()
    target = G.achieved_ratio_target()
    assert target is not None, "达标阈值必须能从 stop_policy.THRESHOLDS 读到"
    assert bb.roofline is not None and bb.roofline.achievable_tf

    good = _replace_roofline(bb, achieved_tf=float(bb.roofline.achievable_tf))
    assert G.s5_verify_gate(good).ok is True, "achieved=achievable 应判达标"
    low = _replace_roofline(bb, achieved_tf=0.5 * float(bb.roofline.achievable_tf),
                            ceiling_tf=None)
    result = G.s5_verify_gate(low)
    assert result.ok is False
    assert result.back_edge is C.StageId.S4_IMPLEMENT, "未达标必须回 S4（实现侧）"
    # 分母缺失：不许拿别的数凑达标，且回 S4 补测量
    missing = _replace_roofline(bb, achieved_tf=None)
    result = G.s5_verify_gate(missing)
    assert result.ok is False and result.back_edge is C.StageId.S4_IMPLEMENT


def test_gate_s6_scenarios():
    """S6 出口：有冠军 + 候选池收口。"""
    bb = _bb()
    assert G.s6_sediment_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还有 todo 候选不该出 S6"
    done = dataclasses.replace(bb, candidates=[])
    assert G.s6_sediment_gate(done).ok is True
    no_best = dataclasses.replace(done, best=None)
    assert G.s6_sediment_gate(no_best).ok is False


def test_achieved_ratio_target_is_single_sourced():
    """达标阈值来自 ``pipeline.stop_policy.THRESHOLDS``（不在 gates 里复制常量）。"""
    from pipeline import stop_policy

    assert G.achieved_ratio_target() == pytest.approx(
        float(stop_policy.THRESHOLDS["achieved_ratio_target"]))
    # 不允许在 gates.py 里出现该字面量（单一来源：改阈值只改 stop_policy）
    source = Path(G.__file__).read_text(encoding="utf-8")
    assert str(float(stop_policy.THRESHOLDS["achieved_ratio_target"])) not in source, \
        "gates.py 里出现了达标阈值字面量（应只从 stop_policy 读）"


# ---------------------------------------------------------------------------
# 3. 迁移边界：不 import engine；stage 机不许复活
# ---------------------------------------------------------------------------
def test_gates_source_does_not_import_engine():
    """``pipeline`` 层边界：gates 不 import engine（不依赖 loop/nextstep/persist）。"""
    tree = ast.parse(Path(G.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not [name for name in imported if name.split(".")[0] == "engine"], \
        "gates 不许 import engine：%r" % imported


def test_stage_machine_modules_are_gone():
    """DELSTAGE 删除的 stage 机不许复活：scheduler 模块不存在、registry 只剩门 shim。"""
    assert importlib.util.find_spec("pipeline.scheduler") is None, \
        "pipeline.scheduler 已被 DELSTAGE 删除（stage 机不再需要）"

    from pipeline import stage_registry as SHIM

    # 兼容 shim 只 re-export 门（同一对象，不是复制）
    assert SHIM.GATES is G.GATES
    assert SHIM.HOOK_GATE_HINTS is G.HOOK_GATE_HINTS
    assert SHIM.GateResult is G.GateResult
    assert SHIM.evaluate_gate is G.evaluate_gate
    # stage 机 API 已删除（故意不保留；shadow 对 StageSpec 注册表是可选探测）
    for name in ("SPECS", "BY_ID", "STAGE_TO_TASK_TYPE", "next_stage",
                 "tools_for_stage", "STAGE_TOOL_ALIASES"):
        assert not hasattr(SHIM, name), "stage 机 API 复活了：%s" % name
