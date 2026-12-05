#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blackboard 渲染与校验的验收测试（P0-D）。

锁四件事：

1. **快照**：固定 fixture 的 brief / status / stage 三种视图与期望文本逐字一致
   （渲染器一旦改了字段顺序/标签，测试必须红，防止「偷偷多渲染一行」）。
2. **行数**：stage ≤60（设计原则第 7 条），brief ≤60，status ≤40；数据再多也靠
   ``clip_lines`` 截断，而不是靠 LLM 自觉别读。
3. **纯函数**：render 期间 ``open`` / ``print`` 一被调用就炸；渲染前后 Blackboard
   的 ``to_dict()`` 必须完全一致（不许「渲染顺手改状态」）。
4. **校验**：非法黑板（负轮次 / 重复候选 / 证据键与 kind 不符 / 证据无 sha /
   stop 与 next_action 矛盾）必须逐条报问题，不抛异常。

注意：本文件**不 import engine**，只测 ``pipeline`` 包本身。
"""
from __future__ import annotations

import copy
import dataclasses
import io
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402

CARD_SHA = "c" * 64
ROOFLINE_SHA = "d" * 64
PMC_SHA = "1" * 64
ISA_SHA = "2" * 64
BEST_SHA = "e" * 64


# ---------------------------------------------------------------------------
# 固定 fixture（快照就是拿它渲染的；改 fixture = 故意改快照）
# ---------------------------------------------------------------------------


def _fixture_stage_spec() -> C.StageSpec:
    return C.StageSpec(
        id=C.StageId.S4_IMPLEMENT,
        purpose="按 plan 落地最小改动，并证明声明的指令真的出现",
        requires=(
            C.ArtifactKind.PLAN,
            C.ArtifactKind.PMC,
            C.ArtifactKind.ISA,
        ),
        tools=("isa_probe", "ablate"),
        produces=(
            C.ArtifactKind.IMPL_CODE,
            C.ArtifactKind.BUILD,
            C.ArtifactKind.ISA_SIDECAR,
        ),
        gate="s4_implement_gate",
        fallback=C.Fallback(
            retry_max=2, goto=C.StageId.S2_ROUTE, mark_refuted=True
        ),
        prompt_template="prompts/stages/s4_implement.md",
    )


def _fixture_blackboard() -> BB.Blackboard:
    return BB.Blackboard(
        spec=BB.CardSpec(
            card="op-moe-layer-l1",
            shapes=("pub-2048", "pub-4096"),
            sha256=CARD_SHA,
            path="Plugins/ops/skills/op-moe-layer-l1",
        ),
        stage=C.StageId.S4_IMPLEMENT,
        iteration=3,
        roofline=BB.RooflineSnapshot(
            binding="grid_quantization",
            denominator_policy="same_shape_measured",
            achieved_tf=89.7,
            achievable_tf=213.9,
            ceiling_tf=213.9,
            measured_ms=0.1872,
            artifact=C.ArtifactRef(
                kind=C.ArtifactKind.ROOFLINE_SNAPSHOT,
                path="runs/roofline/20261206T120000.json",
                sha256=ROOFLINE_SHA,
                ts="20261206T120000",
                producer="derive_roofline",
            ),
        ),
        evidence={
            C.ArtifactKind.PMC: C.ArtifactRef(
                kind=C.ArtifactKind.PMC,
                path="runs/pmc/20261206T120500.json",
                sha256=PMC_SHA,
                ts="20261206T120500",
                producer="pmc_counters",
            ),
            C.ArtifactKind.ISA: C.ArtifactRef(
                kind=C.ArtifactKind.ISA,
                path="runs/isa/20261206T120600.json",
                sha256=ISA_SHA,
                ts="20261206T120600",
                producer="isa_probe",
            ),
        },
        candidates=[
            BB.CandidateState(
                id="impl-kpack",
                level="P2",
                direction="kpack-f16",
                status="accepted",
                expect="0.15 ms",
                cost="mid",
            ),
            BB.CandidateState(
                id="impl-hip-gemm1",
                level="P3",
                direction="hip-grouped-gemm1",
                status="doing",
                expect="≤ 0.18 ms",
                cost="expensive",
                isa_expect=("mfma>=1",),
            ),
            BB.CandidateState(
                id="dense-8x",
                level="P1",
                direction="dense-8x",
                status="refuted",
                expect="不适用",
                cost="expensive",
            ),
            BB.CandidateState(
                id="fuse-combine",
                level="P2",
                direction="combine-epilogue",
                status="todo",
                expect="~9 µs",
                cost="cheap",
            ),
        ],
        history=[
            BB.TrialRef(
                tag="impl-a",
                decision="ACCEPTED",
                strategy="baseline-ref",
                cand_ms=0.1824,
                base_ms=0.1950,
                delta_ratio=-0.0646,
                shape="pub-2048",
                ts="20261206T113000",
                candidate_id="impl-a",
            ),
            BB.TrialRef(
                tag="impl-kpack",
                decision="ACCEPTED",
                strategy="kpack",
                cand_ms=0.15696,
                base_ms=0.1824,
                delta_ratio=-0.1395,
                shape="pub-2048",
                ts="20261206T114500",
                candidate_id="impl-kpack",
            ),
            BB.TrialRef(
                tag="dense-8x",
                decision="REJECTED",
                strategy="dense",
                cand_ms=0.2160,
                base_ms=0.15696,
                delta_ratio=0.3762,
                shape="pub-2048",
                ts="20261206T115500",
                candidate_id="dense-8x",
            ),
        ],
        best=BB.BestKnown(
            tag="impl-kpack",
            shape="pub-2048",
            ms=0.15696,
            iters=50,
            sha256=BEST_SHA,
            source="loop",
            ts="20261206T114500",
        ),
        next_action=C.Action(
            kind="run",
            reason="impl-hip-gemm1 已实现但还没有可 claim 的实测",
            stage=C.StageId.S4_IMPLEMENT,
            command=(
                "python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 "
                "--bench-std results/bench_std.json --report report.md"
            ),
            payload={"candidate": "impl-hip-gemm1", "shape": "pub-2048"},
        ),
        warnings=[
            "evidence[trace] 缺失：本轮没采 kernel_trace，S1 结论只能算半证",
            "roofline 读数采于 12:00，早于 impl 改动（best 是 11:45 的 kpack）",
        ],
    )


def _empty_blackboard() -> BB.Blackboard:
    return BB.Blackboard(
        spec=BB.CardSpec(card="op-empty", shapes=("pub-1",)),
        stage=C.StageId.S0_INTAKE,
    )


# ---------------------------------------------------------------------------
# 快照（生成方式：python3 一次性渲染后回填；改渲染器必须同步改这里）
# ---------------------------------------------------------------------------

# --- BEGIN SNAPSHOT brief ---
BRIEF_SNAPSHOT = """# 简报 · op-moe-layer-l1 · s4_implement · 第 3 轮

## 1. 目标
- 卡        op-moe-layer-l1
- 形状      pub-2048、pub-4096
- 卡面指纹  cccccccc

## 2. 当前最好
- 冠军      impl-kpack 0.15696 ms @ pub-2048 · 50 iters（loop）
- 本轮最好  0.15696 ms

## 3. 瓶颈画像
- 读数      binding=grid_quantization · achieved=89.7 / achievable=213.9 TF · 达成率=41.9% · 分母=same_shape_measured · 实测=0.1872 ms（187.2 µs）

## 4. 证据
- 概览      pmc✓ isa✓ trace—（2 条）
- pmc       11111111 · runs/pmc/20261206T120500.json · ts=20261206T120500 · producer=pmc_counters
- isa       22222222 · runs/isa/20261206T120600.json · ts=20261206T120600 · producer=isa_probe
- trace     —

## 5. 候选与历史
- 候选      4 条（todo=1 doing=1 accepted=1 refuted=1）
- impl-a · ACCEPTED · -6.5% · 0.1824 ms · pub-2048
- impl-kpack · ACCEPTED · -14.0% · 0.15696 ms · pub-2048
- dense-8x · REJECTED · +37.6% · 0.216 ms · pub-2048
- 已封方向  dense-8x

## 6. 下一步
- 下一步    run —— impl-hip-gemm1 已实现但还没有可 claim 的实测
- 命令      python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 --bench-std results/bench_std.json --report report.md
- 参数      candidate=impl-hip-gemm1, shape=pub-2048
- 停止判据  继续（reason=none，action=continue）
- 预算      —（v0 不在 blackboard；由 harness 环境提供）

## 7. 警告
- evidence[trace] 缺失：本轮没采 kernel_trace，S1 结论只能算半证
- roofline 读数采于 12:00，早于 impl 改动（best 是 11:45 的 kpack）"""
# --- END SNAPSHOT brief ---

# --- BEGIN SNAPSHOT status ---
STATUS_SNAPSHOT = """卡片      op-moe-layer-l1
阶段      s4_implement（第 3 轮）
最好      impl-kpack 0.15696 ms
瓶颈      binding=grid_quantization · achieved=89.7 / achievable=213.9 TF · 达成率=41.9% · 分母=same_shape_measured · 实测=0.1872 ms（187.2 µs）
证据      pmc✓ isa✓ trace—（2 条）
候选      4 条（todo=1 doing=1 accepted=1 refuted=1）
历史      impl-a ACCEPTED -6.5%；impl-kpack ACCEPTED -14.0%；dense-8x REJECTED +37.6%
停止      继续（reason=none）
下一步    run —— impl-hip-gemm1 已实现但还没有可 claim 的实测
命令      python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 --bench-std results/bench_std.json --report report.md
参数      candidate=impl-hip-gemm1, shape=pub-2048
警告      evidence[trace] 缺失：本轮没采 kernel_trace，S1 结论只能算半证（共 2 条）"""
# --- END SNAPSHOT status ---

# --- BEGIN SNAPSHOT stage ---
STAGE_SNAPSHOT = """# Stage S4 · op-moe-layer-l1 · 第 3 轮

## 1. 目标
- 卡/形状    op-moe-layer-l1 · pub-2048、pub-4096
- 必须超过   impl-kpack 0.15696 ms
- 阶段职责   按 plan 落地最小改动，并证明声明的指令真的出现

## 2. 当前最好
- 冠军       impl-kpack 0.15696 ms @ pub-2048 · 50 iters（loop）
- 本轮最好   0.15696 ms

## 3. 瓶颈画像
- 读数       binding=grid_quantization · achieved=89.7 / achievable=213.9 TF · 达成率=41.9% · 分母=same_shape_measured · 实测=0.1872 ms（187.2 µs）
- 证据       pmc✓ isa✓ trace— · roofline@dddddddd · 共 2 条

## 4. 本 stage 必需
- 入口 artifact  plan、pmc、isa（已备 2/3；缺 plan）
- 工具          isa_probe、ablate
- 出口 artifact  impl_code、build、isa_sidecar
- 出口门        s4_implement_gate
- 模板          prompts/stages/s4_implement.md
- 失败回退      retry_max=2 · goto=s2_route · 记 refute=是

## 5. 历史摘要
- 候选       4 条（todo=1 doing=1 accepted=1 refuted=1）
- impl-a · ACCEPTED · -6.5% · 0.1824 ms · pub-2048
- impl-kpack · ACCEPTED · -14.0% · 0.15696 ms · pub-2048
- dense-8x · REJECTED · +37.6% · 0.216 ms · pub-2048
- 已封方向   dense-8x

## 6. 预算与停止
- 停止判据  继续（reason=none，action=continue）
- 预算      —（v0 不在 blackboard；由 harness 环境提供）
- 下一步    run —— impl-hip-gemm1 已实现但还没有可 claim 的实测
- 命令      python3 Plugins/ops/engine/loop.py run impl-hip-gemm1 --bench-std results/bench_std.json --report report.md
- 参数      candidate=impl-hip-gemm1, shape=pub-2048

## 警告
- evidence[trace] 缺失：本轮没采 kernel_trace，S1 结论只能算半证
- roofline 读数采于 12:00，早于 impl 改动（best 是 11:45 的 kpack）"""
# --- END SNAPSHOT stage ---


# ---------------------------------------------------------------------------
# 快照与确定性
# ---------------------------------------------------------------------------


class TestSnapshots:
    def test_brief_snapshot(self):
        rendered = BB.render(_fixture_blackboard(), "brief")
        assert rendered == BRIEF_SNAPSHOT

    def test_status_snapshot(self):
        rendered = BB.render(_fixture_blackboard(), "status")
        assert rendered == STATUS_SNAPSHOT

    def test_stage_snapshot_with_spec(self):
        rendered = BB.render(
            _fixture_blackboard(), "stage", stage_spec=_fixture_stage_spec()
        )
        assert rendered == STAGE_SNAPSHOT

    def test_stage_without_spec_is_explicit_not_fabricated(self):
        """没传 StageSpec 时第 4 块必须显示「未提供」，而不是编一个工具清单。"""
        rendered = BB.render(_fixture_blackboard(), "stage")
        assert "未提供 StageSpec" in rendered
        assert len(rendered.splitlines()) <= BB.MAX_STAGE_CONTEXT_LINES

    def test_render_is_deterministic(self):
        bb = _fixture_blackboard()
        for view in ("brief", "status", "stage"):
            assert BB.render(bb, view) == BB.render(bb, view)

    def test_enum_view_matches_string_view(self):
        bb = _fixture_blackboard()
        assert BB.render(bb, C.BlackboardView.BRIEF) == BB.render(bb, "brief")
        assert bb.render("status") == BB.render(bb, "status")

    def test_three_views_are_distinct(self):
        bb = _fixture_blackboard()
        views = {BB.render(bb, "brief"), BB.render(bb, "status"), BB.render(bb, "stage")}
        assert len(views) == 3

    def test_empty_blackboard_renders_dashes_not_crash(self):
        bb = _empty_blackboard()
        assert bb.validate() == [], bb.validate()
        for view in ("brief", "status", "stage"):
            text = BB.render(bb, view)
            assert "—" in text
            assert len(text.splitlines()) <= BB.VIEW_LINE_LIMITS[view]


# ---------------------------------------------------------------------------
# 行数硬约束
# ---------------------------------------------------------------------------


class TestLineCaps:
    def test_stage_never_exceeds_60_lines(self):
        text = BB.render(
            _fixture_blackboard(), "stage", stage_spec=_fixture_stage_spec()
        )
        count = len(text.splitlines())
        assert count <= BB.MAX_STAGE_CONTEXT_LINES, count
        assert count <= 60

    def test_brief_and_status_limits(self):
        bb = _fixture_blackboard()
        assert len(BB.render(bb, "brief").splitlines()) <= BB.VIEW_LINE_LIMITS["brief"]
        assert len(BB.render(bb, "status").splitlines()) <= BB.VIEW_LINE_LIMITS["status"]

    def test_stage_stays_bounded_with_100_history_entries(self):
        bb = dataclasses.replace(
            _fixture_blackboard(),
            history=[
                BB.TrialRef(tag="tag-%03d" % index, decision="REJECTED", delta_ratio=0.01)
                for index in range(100)
            ],
        )
        assert bb.validate() == [], bb.validate()
        text = BB.render(bb, "stage", stage_spec=_fixture_stage_spec())
        assert len(text.splitlines()) <= 60

    def test_many_warnings_are_clipped_with_marker(self):
        bb = dataclasses.replace(
            _fixture_blackboard(), warnings=["warn-%02d" % index for index in range(80)]
        )
        text = BB.render(bb, "brief")
        lines = text.splitlines()
        assert len(lines) <= BB.VIEW_LINE_LIMITS["brief"]
        assert lines[-1].startswith("…（已截断）"), lines[-1]

    def test_clip_lines_unit(self):
        lines = ["line-%d" % index for index in range(100)]
        clipped = BB.clip_lines(lines, 10)
        assert len(clipped) == 10
        assert clipped[-1].startswith("…（已截断）")
        assert BB.clip_lines(lines, 100) == lines
        assert BB.clip_lines([], 5) == []
        with pytest.raises(ValueError):
            BB.clip_lines(lines, 0)
        with pytest.raises(ValueError):
            BB.clip_lines(lines, True)  # bool 是 int 子类，也算非法


# ---------------------------------------------------------------------------
# 纯函数：不读文件、不 print、不改入参
# ---------------------------------------------------------------------------


class TestPurity:
    def test_render_does_not_read_files_or_print(self, monkeypatch):
        def _boom(*args, **kwargs):
            raise AssertionError("render 不许读文件/print")

        monkeypatch.setattr("builtins.open", _boom)
        monkeypatch.setattr(io, "open", _boom)
        monkeypatch.setattr("builtins.print", _boom)
        bb = _fixture_blackboard()
        for view in ("brief", "status", "stage"):
            BB.render(bb, view, stage_spec=_fixture_stage_spec())

    def test_render_does_not_mutate_blackboard(self):
        bb = _fixture_blackboard()
        before = copy.deepcopy(bb.to_dict())
        for view in ("brief", "status", "stage"):
            BB.render(bb, view, stage_spec=_fixture_stage_spec())
        assert bb.to_dict() == before

    def test_unknown_view_raises_value_error(self):
        with pytest.raises(C.ContractError, match="未知 BlackboardView"):
            BB.render(_fixture_blackboard(), "full")

    def test_non_blackboard_type_raises(self):
        with pytest.raises(TypeError):
            BB.render({"card": "x"}, "brief")


# ---------------------------------------------------------------------------
# validate()
# ---------------------------------------------------------------------------


class TestValidate:
    def test_fixture_is_valid(self):
        bb = _fixture_blackboard()
        assert bb.validate() == []

    def test_negative_iteration(self):
        problems = dataclasses.replace(_fixture_blackboard(), iteration=-1).validate()
        assert any("iteration" in item for item in problems), problems

    def test_duplicate_candidate_id(self):
        bb = _fixture_blackboard()
        bb.candidates = bb.candidates + [bb.candidates[0]]
        problems = bb.validate()
        assert any("id 重复" in item for item in problems), problems

    def test_evidence_key_and_kind_must_match(self):
        bb = _fixture_blackboard()
        bb.evidence[C.ArtifactKind.PMC] = C.ArtifactRef(
            kind=C.ArtifactKind.ISA, path="runs/isa.json", sha256=ISA_SHA, producer="isa_probe"
        )
        problems = bb.validate()
        assert any("kind 与键不一致" in item for item in problems), problems

    def test_evidence_without_sha_is_not_evidence(self):
        bb = _fixture_blackboard()
        bb.evidence[C.ArtifactKind.PMC] = C.ArtifactRef(
            kind=C.ArtifactKind.PMC, path="runs/pmc.json", producer="pmc_counters"
        )
        problems = bb.validate()
        assert any("sha256 为空" in item for item in problems), problems

    def test_evidence_without_producer(self):
        bb = _fixture_blackboard()
        bb.evidence[C.ArtifactKind.PMC] = C.ArtifactRef(
            kind=C.ArtifactKind.PMC, path="runs/pmc.json", sha256=PMC_SHA
        )
        problems = bb.validate()
        assert any("producer 为空" in item for item in problems), problems

    def test_best_shape_must_be_one_of_card_shapes(self):
        bb = _fixture_blackboard()
        bb.best = dataclasses.replace(bb.best, shape="pub-9999")
        problems = bb.validate()
        assert any("best.shape" in item for item in problems), problems

    def test_stop_and_next_action_must_agree(self):
        bb = _fixture_blackboard()
        bb.stop = BB.StopState(should_stop=True, reason="budget", action="finish")
        problems = bb.validate()
        assert any("只允许 finish/blocked" in item for item in problems), problems

    def test_finish_action_requires_stop(self):
        bb = _fixture_blackboard()
        bb.next_action = C.Action(kind="finish", reason="已达标")
        problems = bb.validate()
        assert any("停判与动作矛盾" in item for item in problems), problems

    def test_multiline_warning_rejected(self):
        bb = dataclasses.replace(_fixture_blackboard(), warnings=["第一行\n第二行"])
        problems = bb.validate()
        assert any("warnings[0]" in item and "单行" in item for item in problems), problems

    def test_bad_binding_and_denominator_policy(self):
        bb = _fixture_blackboard()
        bb.roofline = dataclasses.replace(bb.roofline, binding="fast", denominator_policy="vibes")
        problems = bb.validate()
        assert any("binding 必须是" in item for item in problems), problems
        assert any("denominator_policy 必须是" in item for item in problems), problems

    def test_unknown_denominator_must_not_fallback(self):
        bb = _fixture_blackboard()
        bb.roofline = dataclasses.replace(
            bb.roofline, denominator_policy="unknown", achievable_tf=213.9
        )
        problems = bb.validate()
        assert any("禁止 fallback" in item for item in problems), problems

    def test_raise_if_invalid_lists_all_problems(self):
        bb = _fixture_blackboard()
        bb.iteration = -1
        bb.warnings = ["ok", ""]
        with pytest.raises(C.ContractError) as excinfo:
            bb.raise_if_invalid()
        message = str(excinfo.value)
        assert "iteration" in message
        assert "warnings[1]" in message


# ---------------------------------------------------------------------------
# JSON 往返
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_blackboard_json_roundtrip(self):
        bb = _fixture_blackboard()
        text = json.dumps(bb.to_dict(), ensure_ascii=False)
        back = BB.Blackboard.from_dict(json.loads(text))
        assert back.to_dict() == bb.to_dict()
        assert back == bb

    def test_evidence_keys_stay_artifact_kinds(self):
        text = json.dumps(_fixture_blackboard().to_dict(), ensure_ascii=False)
        back = BB.Blackboard.from_dict(json.loads(text))
        assert all(isinstance(key, C.ArtifactKind) for key in back.evidence)
        assert back.evidence[C.ArtifactKind.PMC].kind is C.ArtifactKind.PMC

    def test_best_null_roundtrip(self):
        bb = dataclasses.replace(_fixture_blackboard(), best=None)
        back = BB.Blackboard.from_dict(json.loads(json.dumps(bb.to_dict(), ensure_ascii=False)))
        assert back.best is None
        assert back.to_dict() == bb.to_dict()

    def test_roofline_null_roundtrip(self):
        bb = dataclasses.replace(_fixture_blackboard(), roofline=None)
        back = BB.Blackboard.from_dict(json.loads(json.dumps(bb.to_dict(), ensure_ascii=False)))
        assert back.roofline is None

    def test_unknown_artifact_kind_in_evidence_rejected(self):
        payload = _fixture_blackboard().to_dict()
        payload["evidence"]["bogus"] = payload["evidence"]["pmc"]
        with pytest.raises(C.ContractError, match="未知 ArtifactKind"):
            BB.Blackboard.from_dict(payload)

    def test_unknown_top_level_field_rejected(self):
        payload = _fixture_blackboard().to_dict()
        payload["typo_field"] = 1
        with pytest.raises(C.ContractError, match="未知字段"):
            BB.Blackboard.from_dict(payload)

    def test_unsupported_schema_rejected(self):
        payload = _fixture_blackboard().to_dict()
        payload["schema"] = 99
        with pytest.raises(C.ContractError, match="不支持的 schema 版本"):
            BB.Blackboard.from_dict(payload)


# ---------------------------------------------------------------------------
# 文档示例与代码一致（防止 BLACKBOARD-SCHEMA.md 漂移）
# ---------------------------------------------------------------------------


class TestDocExample:
    def test_doc_example_json_parses_and_validates(self):
        doc = REPO / "docs" / "design" / "BLACKBOARD-SCHEMA.md"
        assert doc.exists(), doc
        match = re.search(r"```json\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.S)
        assert match is not None, "文档里必须有 ```json 示例块"
        example = json.loads(match.group(1))
        bb = BB.Blackboard.from_dict(example)
        assert bb.validate() == [], bb.validate()
        # 示例必须真能渲染（不是死 JSON）
        assert BB.render(bb, "brief")
