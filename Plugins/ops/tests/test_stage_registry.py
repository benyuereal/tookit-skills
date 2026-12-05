#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-B 验收：7 个 StageSpec 的注册表（``pipeline/stage_registry.py``）。

这个文件锁六件事（缺一件，注册表就退化成「一张手抄表」）：

1. **7 stage 完整性**：S0–S6 一个不少、顺序 = ``contracts.STAGE_ORDER``；
   每个 StageSpec 的 requires/produces 非空、purpose ≤120 字、fallback 合法、
   gate id 合法且**可调用**（``GATES`` 里能解析出纯谓词）。
2. **工具 id 全部来自 ``tools/registry.py``**：``spec.tools`` 必须逐字等于
   ``tools/registry.py::stage_tools()`` 的派生结果；源码里**不许出现**任何
   手写工具 id（AST/文本双查）；8 个流水线别名必须全被覆盖（不许漏一整类工具）。
3. **gate 可调用且对得上真门**：影子 gate 是纯谓词（不读环境/不拦命令）；
   ``HOOK_GATE_HINTS`` 指到的 ``hooks/ops_gate.py`` 函数必须真实存在且 callable
   —— P2 接线时按这张表换真门。
4. **prompt 模板存在**：每条 ``prompt_template`` 都是仓库里真实文件；渲染
   stage 视图 ≤ ``MAX_STAGE_CONTEXT_LINES``（60 行）且非空。
5. **JSON 往返**：7 条 StageSpec 全都能 ``to_dict → json → from_dict`` 回原值
   （gate 只存 id 的契约不能破）。
6. **fallback 契约**：S4 失败→S2（mark_refuted）、S1 口径矛盾→S0；
   ``contracts.validate_stage_specs()`` 跨 stage 引用全过。

测试**不写死卡的数字**（卡是活文档）：gate 断言用合成 Blackboard 场景，
只有渲染行数上限是契约常量。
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
from pipeline import shadow  # noqa: E402
from pipeline import stage_registry as SR  # noqa: E402

#: 两张真实卡只用来给 gate 提供合法 Blackboard 基线（不写死卡内数字）。
REAL_CARDS = ("op-moe-layer-l1", "op-flash-mla")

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


#: P2-A 给 Blackboard 补了 ``stage_spec``（并与 ``stage`` 做一致性校验）；
#: 换 stage 时同步换 spec，保证输入本身合法。
_BB_FIELDS = {field.name for field in dataclasses.fields(BB.Blackboard)}


def _with_stage(bb: BB.Blackboard, stage: C.StageId) -> BB.Blackboard:
    changes = {}
    if "stage_spec" in _BB_FIELDS:
        changes["stage_spec"] = SR.by_id(stage)
    return dataclasses.replace(bb, stage=stage, **changes)


def _load_hook_gate():
    """按路径加载 ``hooks/ops_gate.py``（只读；仓库惯例，测试里也只读）。"""
    key = "_p2b_ops_gate"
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
# 1. 7 stage 完整性
# ---------------------------------------------------------------------------
def test_seven_stage_specs_complete_and_ordered():
    assert len(SR.SPECS) == 7
    assert SR.ids() == tuple(C.StageId), "7 stage 的顺序/枚举必须逐字等于 contracts.StageId"
    assert SR.BY_ID.keys() == {spec.id for spec in SR.SPECS}

    seen_gates: set[str] = set()
    for spec in SR.SPECS:
        assert isinstance(spec, C.StageSpec)
        assert spec.validate() == [], "StageSpec 自检失败：%r" % (spec.validate(),)
        assert spec.requires and all(isinstance(k, C.ArtifactKind) for k in spec.requires)
        assert spec.produces and all(isinstance(k, C.ArtifactKind) for k in spec.produces)
        assert isinstance(spec.fallback, C.Fallback)
        assert re.match(r"^[a-z][a-z0-9_.]*$", spec.gate), "gate 必须是 gate id：%r" % spec.gate
        assert spec.gate not in seen_gates, "gate id 重复：%r" % spec.gate
        seen_gates.add(spec.gate)
        assert spec.prompt_template.endswith(".md")
        assert len(spec.purpose) <= 120


def test_registry_selfcheck_clean():
    """``stage_registry.validate()`` 是 CI 第一道锁（跨对象引用一次查完）。"""
    problems = SR.validate()
    assert problems == [], "\n".join(problems)


def test_successor_chain_and_terminal():
    order = list(C.STAGE_ORDER)
    for current, nxt in zip(order, order[1:]):
        assert SR.successor(current) is nxt
    assert SR.successor(C.StageId.S6_SEDIMENT) is C.StageId.S6_SEDIMENT, "S6 是终点（没有 S7）"
    for spec in SR.SPECS:
        assert SR.by_id(spec.id) is spec
    assert SR.by_id("S4") is None, "不许模糊匹配"


# ---------------------------------------------------------------------------
# 2. 工具 id 全部来自 tools/registry.py
# ---------------------------------------------------------------------------
def test_tool_ids_derived_from_registry_only():
    tools = SR.TOOLS
    assert len(tools.ids()) == 20, "工具注册表应仍为 20 条（本测试只读）"
    for spec in SR.SPECS:
        assert spec.tools, "%s tools 为空（stage 必须能指到工具）" % spec.id.value
        assert len(set(spec.tools)) == len(spec.tools), "%s tools 有重复" % spec.id.value
        assert spec.tools == SR.tools_for_stage(spec.id), \
            "%s.tools 不是 tools/registry.stage_tools() 的派生结果" % spec.id.value
        unknown = [tool_id for tool_id in spec.tools if tool_id not in tools.BY_ID]
        assert not unknown, "%s 引用了未注册工具：%r" % (spec.id.value, unknown)

    # 8 个流水线别名必须全部被 7 个 stage 覆盖（否则一整类工具没人用）
    covered = {alias for aliases in SR.STAGE_TOOL_ALIASES.values() for alias in aliases}
    assert covered == set(tools.STAGES), "STAGE_TOOL_ALIASES 没覆盖全部流水线 stage 别名"

    # 强约束 1：注册表源码里**不许出现**任何「带引号的工具 id 字面量」
    # （工具清单只在 registry.py；gate 理由里不带引号地提工具名是提示文案，不算清单）。
    source = Path(SR.__file__).read_text(encoding="utf-8")
    hand_written = [
        tool_id for tool_id in tools.ids()
        if re.search(r'["\']%s["\']' % re.escape(tool_id), source)
    ]
    assert not hand_written, "stage_registry 出现了手写工具 id 字面量：%r" % hand_written

    # 强约束 2：每条 StageSpec 的 tools= 必须是 tools_for_stage() 调用，不是元组字面量。
    tree = ast.parse(source)
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        func_name = (
            func.id if isinstance(func, ast.Name)
            else func.attr if isinstance(func, ast.Attribute)
            else ""
        )
        if func_name != "StageSpec":
            continue
        tools_kw = [kw for kw in node.keywords if kw.arg == "tools"]
        assert tools_kw, "StageSpec 缺 tools= 关键字"
        value = tools_kw[0].value
        assert isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
            and value.func.id == "tools_for_stage", \
            "StageSpec.tools 必须是 tools_for_stage() 派生，不许手写清单"
        calls.append(value)
    assert len(calls) == 7, "应能解析出 7 条 StageSpec(tools=tools_for_stage(...))"


def test_primary_tool_is_first_registry_tool():
    for spec in SR.SPECS:
        primary = SR.primary_tool(spec.id)
        assert primary == spec.tools[0]
        # 首选工具必须是该 stage 真的注册过的工具（不是随便挑一个）
        assert primary in SR.TOOLS.stage_tools(SR.STAGE_TOOL_ALIASES[spec.id][0]) or \
            primary in spec.tools


# ---------------------------------------------------------------------------
# 3. gate 可调用 + 对得上真实 hook 门
# ---------------------------------------------------------------------------
def test_every_gate_resolves_to_callable_predicate():
    bb = _bb()
    assert set(SR.GATES) == {spec.gate for spec in SR.SPECS}
    for spec in SR.SPECS:
        fn = SR.gate(spec.gate)
        assert callable(fn), "%s 没有可调用谓词" % spec.gate
        result = SR.evaluate_gate(spec.gate, bb)
        assert isinstance(result, SR.GateResult)
        assert result.validate() == []
        assert result.reasons and all("\n" not in reason for reason in result.reasons)
        # 结果必须 JSON 可往返（要进 scheduler 报告）
        json.loads(json.dumps({
            "ok": result.ok, "reasons": list(result.reasons),
            "back_edge": None if result.back_edge is None else result.back_edge.value,
        }, ensure_ascii=False))


def test_gate_hints_point_to_real_hook_callables():
    """影子 gate 与 hooks/ops_gate.py 的真门必须同名可解析（P2 接线换真门的桥）。"""
    assert set(SR.HOOK_GATE_HINTS) == set(SR.GATES), "每个影子 gate 都必须有真门映射"
    module = _load_hook_gate()
    for shadow_gate, hook_names in SR.HOOK_GATE_HINTS.items():
        assert hook_names, "%s 没登记真门" % shadow_gate
        for name in hook_names:
            fn = getattr(module, name, None)
            assert callable(fn), "%s 指向的 hook 门不存在/不可调用：%s" % (shadow_gate, name)


# ---------------------------------------------------------------------------
# 4. prompt 模板存在 + 渲染 ≤60 行
# ---------------------------------------------------------------------------
def test_prompt_templates_exist_and_render_within_limit():
    bb = _bb()
    for spec in SR.SPECS:
        path = REPO / spec.prompt_template
        assert path.is_file(), "%s prompt 模板不存在：%s" % (spec.id.value, path)
        assert spec.prompt_template == SR.prompt_path(spec.id)
        assert spec.prompt_template.startswith(SR.PROMPT_DIR + "/")

        view = _with_stage(bb, spec.id)
        text = BB.render(view, "stage", stage_spec=spec)
        lines = text.splitlines()
        assert lines, "%s stage 视图空渲染" % spec.id.value
        assert len(lines) <= SR.MAX_STAGE_CONTEXT_LINES, \
            "%s 渲染 %d 行，超上限 %d" % (spec.id.value, len(lines),
                                        SR.MAX_STAGE_CONTEXT_LINES)
        assert len(lines) <= 60
        # 纯函数：同输入两次逐字节相同
        assert text == BB.render(view, "stage", stage_spec=spec)


# ---------------------------------------------------------------------------
# 5. JSON 往返
# ---------------------------------------------------------------------------
def test_stage_specs_json_roundtrip():
    payload = json.loads(json.dumps([spec.to_dict() for spec in SR.SPECS], ensure_ascii=False))
    assert len(payload) == 7
    for raw, spec in zip(payload, SR.SPECS):
        assert C.StageSpec.from_dict(raw) == spec, "%s JSON 往返不一致" % spec.id.value
        assert raw["gate"] == spec.gate
        assert raw["tools"] == list(spec.tools)


# ---------------------------------------------------------------------------
# 6. fallback 契约 + 跨 stage 引用
# ---------------------------------------------------------------------------
def test_fallback_contracts_are_exact():
    s1 = SR.BY_ID[C.StageId.S1_PROFILE]
    s4 = SR.BY_ID[C.StageId.S4_IMPLEMENT]
    assert s1.fallback.goto is C.StageId.S0_INTAKE, "S1 口径矛盾必须回 S0"
    assert s1.fallback.mark_refuted is False, "口径问题不是方向失败，不许记 refuted"
    assert s4.fallback.goto is C.StageId.S2_ROUTE, "S4 实现失败必须回 S2 重路由"
    assert s4.fallback.mark_refuted is True, "S4 失败的方向必须记 refuted"
    assert C.validate_stage_specs(SR.SPECS) == [], "跨 stage 引用（fallback.goto）没过"


def test_stage_to_task_type_is_consistent_with_registry():
    """stage→task_type 与 tools/registry.TASK_STAGE 是同一张表的两个方向。"""
    many_to_one = {(C.StageId.S3_SELECT_PLAN, C.StageId.S4_IMPLEMENT)}
    for spec in SR.SPECS:
        task_type = SR.task_type_for_stage(spec.id)
        assert task_type in SR.TOOLS.TASK_STAGE, \
            "%s 的 task_type=%r 不在 TASK_STAGE" % (spec.id.value, task_type)
        alias = SR.TOOLS.TASK_STAGE[task_type]
        back = SR.stage_by_registry_alias(alias)
        assert back in (None, spec.id) or (spec.id, back) in many_to_one, \
            "%s 的 task_type=%r 反查到 %r（不一致）" % (spec.id.value, task_type, back)
    # 三类别（task 要求至少 implement/ab_test/claim）必须能来回
    for task_type in ("implement", "ab_test", "claim"):
        stage = SR.stage_by_registry_alias(SR.TOOLS.TASK_STAGE[task_type])
        assert stage is not None
        assert SR.task_type_for_stage(stage) == task_type


# ---------------------------------------------------------------------------
# 附加：边界（不 import engine）与合成 gate 场景
# ---------------------------------------------------------------------------
def test_registry_source_does_not_import_engine():
    """P0-D 边界：pipeline 层不 import engine（阶段接线由 loop/shadow 做）。"""
    tree = ast.parse(Path(SR.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not [name for name in imported if name.split(".")[0] == "engine"], \
        "stage_registry 不许 import engine：%r" % imported
    allowed = {"__future__", "importlib", "sys", "pathlib", "dataclasses",
               "json", "contracts", "blackboard"}
    assert all(name.split(".")[0] in allowed or name.startswith(".")
               for name in imported), "出现了预期外的 import：%r" % imported


def _replace_roofline(bb, **changes):
    assert bb.roofline is not None
    return dataclasses.replace(bb, roofline=dataclasses.replace(bb.roofline, **changes))


def test_gate_s0_scenarios():
    """S0 出口：卡面合法 + 有基线（收据或账本）。用合成场景，不依赖卡内数据。"""
    bb = _bb()
    assert SR.s0_intake_gate(bb).ok is True, "真实卡有 base.json/账本，S0 应可出"
    bare = dataclasses.replace(bb, evidence={}, history=[])
    result = SR.s0_intake_gate(bare)
    assert result.ok is False and "基线" in result.reasons[0]
    ledger_only = dataclasses.replace(bb, evidence={}, history=[
        BB.TrialRef(tag="baseline-ref", decision="INCONCLUSIVE")])
    assert SR.s0_intake_gate(ledger_only).ok is True, "首条账本记录也可当基线"


def test_gate_s1_scenarios():
    """S1 出口：三数可判 + 至少一类归因证据；分母 unknown 必须 fail-closed。"""
    bb = _bb()
    assert SR.s1_profile_gate(bb).ok is True
    no_roof = dataclasses.replace(bb, roofline=None)
    assert SR.s1_profile_gate(no_roof).ok is False
    unknown = _replace_roofline(bb, denominator_policy="unknown", achievable_tf=None)
    result = SR.s1_profile_gate(unknown)
    assert result.ok is False and "分母" in result.reasons[0]
    no_evidence = dataclasses.replace(bb, evidence={})
    result = SR.s1_profile_gate(no_evidence)
    assert result.ok is False and ("PMC" in result.reasons[0] or "归因" in result.reasons[0])


def _cand(status: str, cid: str = "cand-x", *, expect: str = "0.15ms"):
    """合成候选（只填 gate 用得到的字段；level 用 P2-A 的默认 unknown）。"""
    return BB.CandidateState(id=cid, direction="d", status=status, expect=expect)


def test_gate_s2_s3_s4_scenarios():
    """S2/S3/S4 出口：全部用合成候选/账本，不依赖卡内候选池状态。"""
    bb = _bb()
    no_cands = dataclasses.replace(bb, candidates=[])
    assert SR.s2_route_gate(no_cands).ok is False
    assert SR.s2_route_gate(dataclasses.replace(bb, candidates=[_cand("todo")])).ok is True
    assert SR.s2_route_gate(dataclasses.replace(bb, candidates=[_cand("dead")])).ok is False

    assert SR.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还没选中（doing）不该出 S3"
    assert SR.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("doing")])).ok is True
    assert SR.s3_select_plan_gate(dataclasses.replace(
        bb, candidates=[_cand("doing", expect="")])).ok is False, "缺 expect 不许出 S3"

    measured = [BB.TrialRef(tag="impl-a", decision="ACCEPTED", candidate_id="impl-a")]
    no_pending = dataclasses.replace(bb, candidates=[], history=measured)
    assert SR.s4_implement_gate(no_pending).ok is True
    assert SR.s4_implement_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还有 todo 候选不该出 S4"
    assert SR.s4_implement_gate(dataclasses.replace(
        no_pending, history=[])).ok is False, "无实测记录不该出 S4"
    no_cid = dataclasses.replace(
        no_pending, history=[BB.TrialRef(tag="impl-a", decision="ACCEPTED")])
    result = SR.s4_implement_gate(no_cid)
    assert result.ok is False and "candidate_id" in result.reasons[0]


def test_gate_s5_scenarios():
    """S5 出口：性能达标才放行；未达标/分母缺失都是 back_edge→S4（fail-closed）。"""
    bb = _bb()
    target = SR.achieved_ratio_target()
    assert target is not None, "达标阈值必须能从 stop_policy.THRESHOLDS 读到"
    assert bb.roofline is not None and bb.roofline.achievable_tf

    good = _replace_roofline(bb, achieved_tf=float(bb.roofline.achievable_tf))
    assert SR.s5_verify_gate(good).ok is True, "achieved=achievable 应判达标"
    low = _replace_roofline(bb, achieved_tf=0.5 * float(bb.roofline.achievable_tf),
                            ceiling_tf=None)
    result = SR.s5_verify_gate(low)
    assert result.ok is False
    assert result.back_edge is C.StageId.S4_IMPLEMENT, "未达标必须回 S4（实现侧）"
    # 分母缺失：不许拿别的数凑达标，且回 S4 补测量
    missing = _replace_roofline(bb, achieved_tf=None)
    result = SR.s5_verify_gate(missing)
    assert result.ok is False and result.back_edge is C.StageId.S4_IMPLEMENT


def test_gate_s6_scenarios():
    """S6 出口：有冠军 + 候选池收口。"""
    bb = _bb()
    assert SR.s6_sediment_gate(dataclasses.replace(
        bb, candidates=[_cand("todo")])).ok is False, "还有 todo 候选不该出 S6"
    done = dataclasses.replace(bb, candidates=[])
    assert SR.s6_sediment_gate(done).ok is True
    no_best = dataclasses.replace(done, best=None)
    assert SR.s6_sediment_gate(no_best).ok is False
