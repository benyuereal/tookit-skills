#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pipeline 契约的验收测试（P0-D）。

锁四件事：

1. **JSON 往返**：每个 dataclass 都能 ``to_dict → json.dumps → json.loads → from_dict``
   回到原值（枚举不泄漏成 Python 对象）。
2. **非法 artifact 拒**：``from_dict`` 遇到未知 ``kind`` / 未知字段 / 缺字段必须炸，
   不许静默吞（静默吞掉的 typo 会在 P1 变成「证据门看不见 artifact」）。
3. **StageSpec 校验**：空 purpose、重复 artifact、非法 gate、未知 fallback.goto
   都要逐条报出来；跨 stage 引用（工具 / goto）要单独查。
4. **P0 边界**：contracts 只依赖标准库（不 import engine），且 gate 只存 id
   （可调用对象不可 JSON 化，P1 才由 gate 注册表解析）。
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
import sys
from enum import Enum
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import contracts as C  # noqa: E402

SHA = "a" * 64
SHA_OTHER = "b" * 64


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _pmc_ref() -> C.ArtifactRef:
    return C.ArtifactRef(
        kind="pmc",
        path="runs/pmc/20261206T120000.json",
        sha256=SHA,
        ts="20261206T120000",
        producer="pmc_counters",
    )


def _tool() -> C.ToolSpec:
    return C.ToolSpec(
        id="pmc_counters",
        mcp_name="pmc_counters",
        stages=(C.StageId.S1_PROFILE, C.StageId.S5_VERIFY),
        collects=C.ArtifactKind.PMC,
        freshness=C.Freshness(source_sha=True, ttl_s=3600),
        cost="mid",
        prompt="我要归因瓶颈，但还没有 PMC 计数",
        owner_gate="gates.evidence.pmc",
    )


def _fallback() -> C.Fallback:
    return C.Fallback(
        retry_max=2, goto=C.StageId.S2_ROUTE, mark_refuted=True, stop=False
    )


def _stage() -> C.StageSpec:
    return C.StageSpec(
        id=C.StageId.S4_IMPLEMENT,
        purpose="按 plan 落地最小改动，并证明声明的指令真的出现",
        requires=(C.ArtifactKind.PLAN, C.ArtifactKind.PMC, C.ArtifactKind.ISA),
        tools=("isa_probe", "ablate"),
        produces=(C.ArtifactKind.IMPL_CODE, C.ArtifactKind.BUILD, C.ArtifactKind.ISA_SIDECAR),
        gate="s4_implement_gate",
        fallback=_fallback(),
        prompt_template="prompts/stages/s4_implement.md",
    )


def _action() -> C.Action:
    return C.Action(
        kind="run",
        reason="实现层还有 2 个待测候选",
        stage=C.StageId.S4_IMPLEMENT,
        command="python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 --bench-std results/bench_std.json",
        payload={"candidate": "impl-hip-gemm1", "shape": "pub-2048"},
    )


def _json_roundtrip(obj):
    text = json.dumps(obj.to_dict(), ensure_ascii=False)
    return type(obj).from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# ArtifactKind
# ---------------------------------------------------------------------------


class TestArtifactKind:
    def test_values_are_snake_case_and_unique(self):
        values = [member.value for member in C.ArtifactKind]
        assert len(set(values)) == len(values)
        for value in values:
            assert re.match(r"^[a-z][a-z0-9_]*$", value), value

    def test_parse_accepts_member_and_value(self):
        for member in C.ArtifactKind:
            assert C.ArtifactKind.parse(member) is member
            assert C.ArtifactKind.parse(member.value) is member

    def test_unknown_value_rejected_with_legal_values(self):
        with pytest.raises(C.ContractError) as excinfo:
            C.ArtifactKind.parse("bogus")
        message = str(excinfo.value)
        assert "未知 ArtifactKind" in message
        assert "pmc" in message  # 报错要列出合法值，否则 agent 没法修

    def test_non_string_rejected(self):
        with pytest.raises(C.ContractError, match="期望字符串枚举值"):
            C.ArtifactKind.parse(1)


# ---------------------------------------------------------------------------
# ArtifactRef
# ---------------------------------------------------------------------------


class TestArtifactRef:
    def test_json_roundtrip_keeps_enum(self):
        ref = _pmc_ref()
        back = _json_roundtrip(ref)
        assert back == ref
        assert back.kind is C.ArtifactKind.PMC
        assert back.sha256 == SHA

    def test_kind_string_coerced_on_construction(self):
        ref = C.ArtifactRef(kind="isa", path="runs/isa.json")
        assert ref.kind is C.ArtifactKind.ISA

    def test_unknown_artifact_kind_rejected(self):
        with pytest.raises(C.ContractError, match="未知 ArtifactKind"):
            C.ArtifactRef.from_dict({"kind": "bogus", "path": "x"})

    def test_unknown_field_rejected_not_silently_dropped(self):
        with pytest.raises(C.ContractError, match="未知字段"):
            C.ArtifactRef.from_dict({"kind": "pmc", "path": "x", "sha": SHA})

    def test_missing_required_field_rejected(self):
        with pytest.raises(C.ContractError, match="缺字段"):
            C.ArtifactRef.from_dict({"kind": "pmc"})

    def test_bad_sha256_is_a_validation_problem(self):
        problems = C.ArtifactRef(kind="pmc", path="x", sha256="deadbeef").validate()
        assert any("sha256" in item for item in problems), problems

    def test_parent_traversal_rejected(self):
        problems = C.ArtifactRef(kind="pmc", path="runs/../../etc/passwd").validate()
        assert any(".." in item for item in problems), problems

    def test_bad_timestamp_rejected(self):
        problems = C.ArtifactRef(
            kind="pmc", path="x", sha256=SHA, ts="2026/12/06 12:00"
        ).validate()
        assert any("ts 格式" in item for item in problems), problems

    def test_good_ref_has_no_problems(self):
        assert _pmc_ref().validate() == []


# ---------------------------------------------------------------------------
# Freshness / ToolSpec
# ---------------------------------------------------------------------------


class TestFreshnessAndToolSpec:
    def test_freshness_roundtrip(self):
        fresh = C.Freshness(source_sha=False, ttl_s=0)
        assert _json_roundtrip(fresh) == fresh

    def test_freshness_negative_ttl_rejected(self):
        problems = C.Freshness(ttl_s=-1).validate()
        assert any("ttl_s" in item for item in problems), problems

    def test_tool_roundtrip_with_stage_tuple(self):
        tool = _tool()
        back = _json_roundtrip(tool)
        assert back == tool
        assert back.stages == (C.StageId.S1_PROFILE, C.StageId.S5_VERIFY)
        assert back.collects is C.ArtifactKind.PMC
        assert back.freshness == C.Freshness(source_sha=True, ttl_s=3600)

    def test_stages_list_coerced_to_stage_id(self):
        tool = C.ToolSpec(
            id="isa_probe",
            mcp_name="isa_probe",
            stages=("s1_profile", "s4_implement"),
            collects="isa",
        )
        assert tool.stages[0] is C.StageId.S1_PROFILE

    def test_tool_validate_reports_bad_cost_and_empty_stages(self):
        tool = C.ToolSpec(
            id="Bad-ID",
            mcp_name="pmc_counters",
            stages=(),
            collects=C.ArtifactKind.PMC,
            cost="free",
            prompt="",
        )
        problems = tool.validate()
        joined = "\n".join(problems)
        assert "id 必须是 snake_case" in joined
        assert "stages 不能为空" in joined
        assert "cost 必须是" in joined
        assert "prompt 不能为空" in joined

    def test_tool_unknown_collects_rejected(self):
        with pytest.raises(C.ContractError, match="未知 ArtifactKind"):
            C.ToolSpec.from_dict(
                {
                    "id": "pmc_counters",
                    "mcp_name": "pmc_counters",
                    "stages": ["s1_profile"],
                    "collects": "bogus",
                }
            )

    def test_tool_unknown_stage_rejected(self):
        with pytest.raises(C.ContractError, match="未知 StageId"):
            C.ToolSpec.from_dict(
                {
                    "id": "pmc_counters",
                    "mcp_name": "pmc_counters",
                    "stages": ["s9_nowhere"],
                    "collects": "pmc",
                }
            )


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


class TestFallback:
    def test_roundtrip_with_goto(self):
        fallback = _fallback()
        back = _json_roundtrip(fallback)
        assert back == fallback
        assert back.goto is C.StageId.S2_ROUTE

    def test_roundtrip_without_goto(self):
        fallback = C.Fallback(retry_max=0)
        assert _json_roundtrip(fallback) == fallback
        assert fallback.to_dict()["goto"] is None

    def test_stop_and_goto_are_mutually_exclusive(self):
        problems = C.Fallback(retry_max=1, goto=C.StageId.S2_ROUTE, stop=True).validate()
        assert any("互斥" in item for item in problems), problems

    def test_retry_max_bounds(self):
        assert C.Fallback(retry_max=-1).validate()
        assert C.Fallback(retry_max=6).validate()
        assert C.Fallback(retry_max=5).validate() == []

    def test_unknown_goto_stage_rejected(self):
        with pytest.raises(C.ContractError, match="未知 StageId"):
            C.Fallback.from_dict({"retry_max": 1, "goto": "s9_nowhere"})


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


class TestAction:
    def test_roundtrip(self):
        action = _action()
        back = _json_roundtrip(action)
        assert back == action
        assert back.kind is C.ActionKind.RUN
        assert back.stage is C.StageId.S4_IMPLEMENT
        assert back.payload == {"candidate": "impl-hip-gemm1", "shape": "pub-2048"}

    def test_run_without_command_rejected(self):
        problems = C.Action(kind="run", reason="跑一把").validate()
        assert any("必须给 command" in item for item in problems), problems

    def test_finish_requires_reason(self):
        problems = C.Action(kind="finish", reason="").validate()
        assert any("reason 不能为空" in item for item in problems), problems

    def test_analyze_requires_tool(self):
        problems = C.Action(kind="analyze", reason="归因").validate()
        assert any("必须给 tool" in item for item in problems), problems

    def test_multiline_command_rejected(self):
        problems = C.Action(
            kind="run", reason="跑", command="loop.py run a\nrm -rf /tmp/x"
        ).validate()
        assert any("command 必须单行" in item for item in problems), problems

    def test_non_json_payload_rejected_at_construction(self):
        with pytest.raises(C.ContractError, match="不是纯 JSON"):
            C.Action(kind="run", reason="跑", command="x", payload={"obj": object()})

    def test_payload_normalized_for_roundtrip(self):
        action = C.Action(
            kind="run", reason="跑", command="x", payload={"steps": (1, 2)}
        )
        assert action.payload == {"steps": [1, 2]}
        assert _json_roundtrip(action) == action

    def test_unknown_kind_rejected(self):
        with pytest.raises(C.ContractError, match="未知 ActionKind"):
            C.Action.from_dict({"kind": "vibe", "reason": "随便"})

    def test_action_roundtrip_minimal(self):
        action = C.Action(kind="wait", reason="GPU 被占，等 2 分钟")
        assert _json_roundtrip(action) == action
        assert action.validate() == []

    def test_blocked_field_and_backward_compatible_from_dict(self):
        """FIX1（P5-F S2）：blocked 进 Action 契约；历史 JSON（无该字段）仍可读。"""
        problem = C.GateProblem(
            rule_id="upstream.has_impl",
            threshold="has_impl=true",
            current="has_impl=false",
            how_to_satisfy="先写实现并构建",
        )
        action = C.Action(
            kind="blocked",
            reason="缺实现证据",
            task_type="implement",
            blocked=(problem,),
        )
        assert action.blocked == (problem,)
        assert action.validate() == []
        payload = action.to_dict()
        assert payload["blocked"] == [problem.to_dict()]
        assert _json_roundtrip(action) == action

        # 向后兼容：旧 Action JSON 没有 blocked 键 → 默认空元组
        legacy = dict(payload)
        legacy.pop("blocked")
        assert C.Action.from_dict(legacy).blocked == ()

    def test_blocked_accepts_mappings_and_rejects_garbage(self):
        action = C.Action(
            kind="blocked",
            reason="缺证据",
            blocked=[{"rule_id": "upstream.has_spec"}, {"rule_id": "state.blocked"}],
        )
        assert [item.rule_id for item in action.blocked] == [
            "upstream.has_spec",
            "state.blocked",
        ]
        with pytest.raises(C.ContractError):
            C.Action(kind="wait", reason="等", blocked="not-a-list")
        with pytest.raises(C.ContractError):
            C.Action(kind="wait", reason="等", blocked=[{"severity": "block"}])

    def test_blocked_duplicate_rule_id_reported_by_validate(self):
        action = C.Action(
            kind="blocked",
            reason="缺证据",
            blocked=[{"rule_id": "state.blocked"}, {"rule_id": "state.blocked"}],
        )
        assert any("重复 rule_id" in item for item in action.validate()), action.validate()


# ---------------------------------------------------------------------------
# StageSpec
# ---------------------------------------------------------------------------


class TestStageSpec:
    def test_roundtrip(self):
        stage = _stage()
        back = _json_roundtrip(stage)
        assert back == stage
        assert back.fallback == stage.fallback
        assert back.requires == stage.requires

    def test_valid_stage_has_no_problems(self):
        assert _stage().validate() == []

    def test_empty_purpose_rejected(self):
        stage = dataclasses.replace(_stage(), purpose="  ")
        assert any("purpose" in item for item in stage.validate())

    def test_multiline_purpose_rejected(self):
        stage = dataclasses.replace(_stage(), purpose="第一行\n第二行")
        assert any("purpose 必须单行" in item for item in stage.validate())

    def test_duplicate_produces_rejected(self):
        stage = dataclasses.replace(
            _stage(), produces=(C.ArtifactKind.BUILD, C.ArtifactKind.BUILD)
        )
        assert any("produces 有重复" in item for item in stage.validate())

    def test_empty_requires_rejected(self):
        stage = dataclasses.replace(_stage(), requires=())
        assert any("requires 不能为空" in item for item in stage.validate())

    def test_bad_prompt_template_rejected(self):
        stage = dataclasses.replace(_stage(), prompt_template="prompts/stages/s4.md.j2")
        assert any("prompt_template 必须是 .md" in item for item in stage.validate())

    def test_bad_gate_id_rejected(self):
        stage = dataclasses.replace(_stage(), gate="S4 Gate!")
        assert any("gate 必须是 gate id" in item for item in stage.validate())

    def test_fallback_problems_are_prefixed(self):
        stage = dataclasses.replace(
            _stage(), fallback=C.Fallback(retry_max=-1)
        )
        problems = stage.validate()
        assert any(item.startswith("fallback.") for item in problems), problems

    def test_unknown_artifact_in_requires_rejected(self):
        payload = _stage().to_dict()
        payload["requires"] = ["plan", "bogus"]
        with pytest.raises(C.ContractError, match="未知 ArtifactKind"):
            C.StageSpec.from_dict(payload)


# ---------------------------------------------------------------------------
# 跨 stage 校验
# ---------------------------------------------------------------------------


class TestValidateStageSpecs:
    def _stages(self):
        s1 = C.StageSpec(
            id=C.StageId.S1_PROFILE,
            purpose="把为什么慢变成可复核画像",
            requires=(C.ArtifactKind.SPEC,),
            tools=("pmc_counters",),
            produces=(C.ArtifactKind.ROOFLINE_SNAPSHOT, C.ArtifactKind.PMC),
            gate="s1_profile_gate",
            fallback=C.Fallback(retry_max=1),
            prompt_template="prompts/stages/s1_profile.md",
        )
        s4 = C.StageSpec(
            id=C.StageId.S4_IMPLEMENT,
            purpose="按 plan 落地最小改动",
            requires=(C.ArtifactKind.PLAN,),
            tools=("pmc_counters",),
            produces=(C.ArtifactKind.IMPL_CODE,),
            gate="s4_implement_gate",
            fallback=C.Fallback(retry_max=2, goto=C.StageId.S1_PROFILE, mark_refuted=True),
            prompt_template="prompts/stages/s4_implement.md",
        )
        return [s1, s4]

    def test_happy_path_no_problems(self):
        assert C.validate_stage_specs(self._stages(), [_tool()]) == []

    def test_duplicate_stage_id_reported(self):
        stages = self._stages()
        problems = C.validate_stage_specs(stages + [stages[0]])
        assert any("stage id 重复" in item for item in problems), problems

    def test_unknown_tool_reference_reported(self):
        problems = C.validate_stage_specs(self._stages(), [_tool()])
        assert problems == []
        bad = dataclasses.replace(self._stages()[0], tools=("not_a_tool",))
        problems = C.validate_stage_specs([bad], [_tool()])
        assert any("未注册工具" in item for item in problems), problems

    def test_unknown_goto_reported(self):
        bad = dataclasses.replace(
            self._stages()[0], fallback=C.Fallback(goto=C.StageId.S6_SEDIMENT)
        )
        problems = C.validate_stage_specs([bad])
        assert any("fallback.goto 指向不存在" in item for item in problems), problems

    def test_goto_self_reported(self):
        bad = dataclasses.replace(
            self._stages()[0], fallback=C.Fallback(goto=C.StageId.S1_PROFILE)
        )
        problems = C.validate_stage_specs([bad])
        assert any("指向自己" in item for item in problems), problems

    def test_tool_specs_are_validated_too(self):
        broken = dataclasses.replace(_tool(), cost="free")
        problems = C.validate_stage_specs(self._stages(), [broken])
        assert any(item.startswith("tool[pmc_counters]") for item in problems), problems


# ---------------------------------------------------------------------------
# 序列化总检 + P0 边界
# ---------------------------------------------------------------------------


class TestSerializationAndBoundary:
    def test_full_bundle_json_roundtrip(self):
        bundle = {
            "artifact": _pmc_ref(),
            "freshness": C.Freshness(),
            "tool": _tool(),
            "fallback": _fallback(),
            "stage": _stage(),
            "action": _action(),
        }
        text = json.dumps(
            {key: value.to_dict() for key, value in bundle.items()}, ensure_ascii=False
        )
        payload = json.loads(text)
        assert C.ArtifactRef.from_dict(payload["artifact"]) == bundle["artifact"]
        assert C.Freshness.from_dict(payload["freshness"]) == bundle["freshness"]
        assert C.ToolSpec.from_dict(payload["tool"]) == bundle["tool"]
        assert C.Fallback.from_dict(payload["fallback"]) == bundle["fallback"]
        assert C.StageSpec.from_dict(payload["stage"]) == bundle["stage"]
        assert C.Action.from_dict(payload["action"]) == bundle["action"]

    @pytest.mark.parametrize(
        "obj", [_pmc_ref(), C.Freshness(), _tool(), _fallback(), _stage(), _action()]
    )
    def test_to_dict_has_no_enum_instances(self, obj):
        def walk(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    assert not isinstance(key, Enum), key
                    walk(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    walk(item)
            else:
                assert not isinstance(value, Enum), value

        walk(obj.to_dict())

    def test_dumps_and_loads_helpers(self):
        text = C.dumps(_stage())
        assert C.loads(text, C.StageSpec) == _stage()
        assert "s4_implement" in text

    def test_contracts_does_not_import_engine(self):
        """P0 纪律：contracts 只依赖标准库，绝不 import engine（避免循环依赖）。"""
        path = OPS / "pipeline" / "contracts.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.append(node.module)
        assert modules, "居然没扫到 import，检查测试本身"
        for module in modules:
            root = module.split(".")[0]
            assert root not in {"engine", "Plugins", "scripts"}, "contracts 不许 import %s" % module
            assert root in {
                "__future__",
                "json",
                "re",
                "dataclasses",
                "enum",
                "collections",
                "typing",
            }, "contracts 引入了非标准库依赖：%s" % module

    def test_gate_is_id_not_callable(self):
        """gate 只存字符串 id：可调用对象不可 JSON 化，必须在 P1 由注册表解析。"""
        stage = _stage()
        assert isinstance(stage.gate, str)
        assert not callable(stage.gate)
        json.dumps(stage.to_dict(), ensure_ascii=False)

    def test_dataclasses_are_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            _stage().purpose = "改了"  # type: ignore[misc]

    def test_blackboard_view_enum_values(self):
        assert {view.value for view in C.BlackboardView} == {"brief", "status", "stage"}
        assert C.BlackboardView.parse("stage") is C.BlackboardView.STAGE
        with pytest.raises(C.ContractError, match="未知 BlackboardView"):
            C.BlackboardView.parse("full")

    def test_stage_order_is_s0_to_s6(self):
        assert [stage.value for stage in C.STAGE_ORDER] == [
            "s0_intake",
            "s1_profile",
            "s2_route",
            "s3_select_plan",
            "s4_implement",
            "s5_verify",
            "s6_sediment",
        ]
        assert C.StageId.S4_IMPLEMENT.short == "S4"
