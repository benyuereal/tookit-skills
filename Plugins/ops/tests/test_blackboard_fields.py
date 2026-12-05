#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-A 验收：Blackboard 字段补全 + 枚举单源。

P1-B 的 ``updates/handoff/P1-B-NOTES.md`` 列了 12 项缺口（binding 两套枚举 /
denominator 旧 schema / next_action / stop_policy / ActionKind / ledger 摘要 /
round_best / refutes / StageSpec 注册表 / budget / 证据新鲜度 / 变体可运行性）。
P2-A 逐项补字段与枚举，**仍不接运行时**（loop/nextstep/brief/status 零改动）。

本文件锁五件事（不 import engine 运行时：engine 源码只用 ``ast`` 读字面量）：

1. **枚举单源**：contracts.BINDINGS 与 perf_targets.BINDING_VALUES 取并集一致；
   ActionKind 覆盖 nextstep 的 12 类 task_type；ArtifactKind 覆盖 tools/registry；
   stage 别名覆盖 tools/registry.STAGES。全部用 AST 读源码断言，运行期不 import。
2. **新字段合法**：CandidateState.refutes / level=unknown、BestKnown.runnable、
   StopState.directive(s)、LedgerSummary / BudgetState / FreshnessState 的
   校验与 JSON 往返。
3. **Blackboard 完整性**：新字段默认值不改变旧渲染（P0-D 快照仍绿）；完整 payload
   JSON 往返不变；非法组合（stage_spec 阶段错配 / freshness 键值不符）必须报问题。
4. **真实卡只读投影**：moe + flash-mla 两张卡的账本/新鲜度/冠军可运行性/候选
   level 兼容都真的填上了，且构建前后卡面产物指纹不变。
5. **对账门槛**：``shadow_compare()`` 的 unexplained=0；binding 枚举统一与
   「level 缺失不再丢候选」让 roofline.binding_view / candidates.ids 转为 match；
   12 项 gap 全部带 state + p2。

数据是**活卡**：断言只用「与实时数据同源」的关系（len(records) == ledger.total 等），
不写死 ms/条数。
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import shadow as S  # noqa: E402
from pipeline.blackboard import render as render_view  # noqa: E402

SHA = "a" * 64
CARDS = ("op-moe-layer-l1", "op-flash-mla")


def _card(name: str) -> Path:
    return OPS / "skills" / name


def _literal_assign(source: Path, name: str):
    """从源码里取 ``NAME = <literal>`` 的值（AST，不 import——避免拖起 engine）。"""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise AssertionError("%s 里找不到字面量 %s" % (source, name))


def _engine_source(name: str) -> Path:
    path = OPS / "engine" / (name + ".py")
    assert path.is_file(), path
    return path


# ---------------------------------------------------------------------------
# 1. 枚举单源（AST 读源码，不 import engine）
# ---------------------------------------------------------------------------


class TestEnumSingleSource:
    def test_binding_single_source_is_union_of_both_old_sets(self):
        """P1-B 缺口 binding_enum：Blackboard 8 值 vs perf_targets 9 值 → 取并集。"""
        perf_values = set(_literal_assign(_engine_source("perf_targets"), "BINDING_VALUES"))
        contract_values = set(C.BINDINGS)
        assert perf_values <= contract_values, (
            "perf_targets 判出的 binding 必须都能在 contracts.BINDINGS 里渲染：缺 %s"
            % (perf_values - contract_values)
        )
        # 历史渲染用过、perf_targets 没有的 dispatch 也必须保留
        assert {"occupancy", "mixed", "dispatch"} <= contract_values
        # 10 个规范值（8 旧 + occupancy/mixed - dispatch 已含）——多了说明有人又开了第二套
        assert len(contract_values) == len(set(C.BINDINGS)) == 10
        # 每个值都能被枚举解析（单源不是 tuple 拍脑袋）
        for value in C.BINDINGS:
            assert C.Binding.parse(value).value == value

    def test_normalize_binding_is_idempotent_and_fail_closed(self):
        """别名归一：认得的写法归一，认不得的一律 unknown（不静默翻译成别的瓶颈）。"""
        for value in C.BINDINGS:
            assert C.normalize_binding(value) == value
            assert C.normalize_binding(value.upper()) == value
        assert C.normalize_binding("launch") == "dispatch"
        assert C.normalize_binding("memory_bound") == "memory"
        assert C.normalize_binding("bandwidth") == "memory"
        assert C.normalize_binding("none") == "unknown"
        assert C.normalize_binding("") == "unknown"
        assert C.normalize_binding("fast") == "unknown"
        assert C.normalize_binding(None) == "unknown"
        for raw in ("occupancy", "mixed", "launch", "fast", "", None):
            once = C.normalize_binding(raw)
            assert C.normalize_binding(once) == once, "normalize_binding 不幂等：%r" % (raw,)

    def test_denominator_rank_policy_single_source(self):
        """P1-B 缺口 denominator_legacy：rank-3 独立成 legacy_roofline，不再冒充 dense。"""
        policy = _literal_assign(_engine_source("perf_targets"), "DENOMINATOR_POLICY")
        ranks = {item["rank"] for item in policy}
        assert ranks == {1, 2, 3, 4}
        assert set(S.DENOMINATOR_BY_RANK) == ranks, "rank 映射表必须覆盖 ADR-001 四档"
        assert set(S.DENOMINATOR_BY_RANK.values()) <= set(BB.DENOMINATOR_POLICIES)
        assert S.DENOMINATOR_BY_RANK[3] == C.LEGACY_ROOFLINE
        assert C.LEGACY_ROOFLINE in BB.DENOMINATOR_POLICIES
        # unknown 档不允许配 achievable（黑色 board 校验器也锁，这里锁枚举本身）
        assert "unknown" in BB.DENOMINATOR_POLICIES
        assert C.LEGACY_ROOFLINE != "dense_reference"

    def test_action_kind_covers_all_nextstep_task_types(self):
        """P1-B 缺口 action_kinds：12 类 task_type + fix 全部可映射。"""
        task_types = _literal_assign(_engine_source("nextstep"), "TASK_TYPES")
        aliases = _literal_assign(_engine_source("nextstep"), "ACTION_ALIAS")
        assert len(task_types) == 12
        for task_type in task_types:
            kind = C.action_kind_for_task(task_type)
            assert kind is not None, "task_type=%r 没有 ActionKind 映射" % (task_type,)
            assert isinstance(kind, C.ActionKind)
        for task_type, alias in aliases.items():
            assert C.action_kind_for_task(alias) is not None
            assert C.ACTION_KIND_BY_TASK[task_type] is C.ACTION_KIND_BY_TASK[alias]
        for required in ("implement", "explore", "card", "ablate", "isa", "paired",
                         "claim", "promote", "deliver", "sediment", "fix"):
            assert C.ActionKind.parse(required).value == required
        assert C.action_kind_for_task("vibe") is None
        with pytest.raises(C.ContractError, match="未知 ActionKind"):
            C.ActionKind.parse("vibe")

    def test_artifact_kind_covers_tools_registry(self):
        """ArtifactKind 补齐 tools/registry.py::ARTIFACT_KINDS（P2-B StageSpec 要用）。"""
        tools = _literal_assign(OPS / "tools" / "registry.py", "ARTIFACT_KINDS")
        missing = []
        for value in tools:
            if value == "none":  # 「不产出产物」不是一种 artifact
                continue
            try:
                C.ArtifactKind.parse(value)
            except C.ContractError:
                missing.append(value)
        assert not missing, "ArtifactKind 缺 tools/registry 的产物种类：%s" % missing
        assert {"att", "stack", "bench", "ablation", "diagnosis", "closed_loop"} <= {
            kind.value for kind in C.ArtifactKind
        }

    def test_stage_names_cover_tools_registry_stages(self):
        """stage 别名单源：tools/registry.STAGES 8 个 → 7 个 StageId（select/plan 都归 S3）。"""
        stages = _literal_assign(OPS / "tools" / "registry.py", "STAGES")
        assert tuple(stages) == C.STAGE_NAMES
        assert C.stage_id_from_name("select") is C.StageId.S3_SELECT_PLAN
        assert C.stage_id_from_name("plan") is C.StageId.S3_SELECT_PLAN
        assert C.stage_id_from_name("verify") is C.StageId.S5_VERIFY
        assert C.stage_id_from_name("s4_implement") is C.StageId.S4_IMPLEMENT
        assert C.stage_id_from_name("bogus") is None
        assert set(C.STAGE_NAME_TO_ID) == set(stages)
        assert set(C.STAGE_NAME_TO_ID.values()) == set(C.STAGE_ORDER)


# ---------------------------------------------------------------------------
# 2. 新字段：校验 + JSON 往返
# ---------------------------------------------------------------------------


class TestCandidateFields:
    def test_level_unknown_is_explicit_not_a_p_level(self):
        candidate = BB.CandidateState(id="c1", direction="d")
        assert candidate.level == BB.LEVEL_UNKNOWN
        assert candidate.level_known is False
        assert candidate.refutes == 0
        assert candidate.validate() == []
        for level in BB.CANDIDATE_LEVELS:
            assert BB.CandidateState(id="c", level=level, direction="d").level_known is True

    def test_refutes_roundtrip_and_bounds(self):
        candidate = BB.CandidateState(
            id="impl-a", level="P2", direction="tiling", status="refuted", refutes=3
        )
        assert candidate.validate() == []
        back = BB.CandidateState.from_dict(json.loads(json.dumps(candidate.to_dict())))
        assert back == candidate and back.refutes == 3
        assert any("refutes 不能为负" in item
                   for item in BB.CandidateState(id="c", direction="d", refutes=-1).validate())
        assert any("refutes 超出合理范围" in item
                   for item in BB.CandidateState(id="c", direction="d", refutes=10 ** 6).validate())

    def test_old_candidate_json_without_new_fields_still_reads(self):
        """schema 兼容：P1-B 写出的候选 JSON 没有 level/refutes 也能读。"""
        candidate = BB.CandidateState.from_dict({"id": "c1", "level": "P1", "direction": "d"})
        assert candidate.validate() == [] and candidate.refutes == 0
        candidate2 = BB.CandidateState.from_dict({"id": "c2", "direction": "d"})
        assert candidate2.level == BB.LEVEL_UNKNOWN
        assert any("level 必须是" in item
                   for item in BB.CandidateState(id="c", level="P9", direction="d").validate())


class TestBestKnownRunnable:
    def test_runnable_tristate_roundtrip(self):
        for runnable in (True, False, None):
            best = BB.BestKnown(tag="impl-a", shape="pub-2048", ms=0.18, runnable=runnable)
            assert best.validate() == []
            back = BB.BestKnown.from_dict(json.loads(json.dumps(best.to_dict())))
            assert back == best and back.runnable is runnable
        with pytest.raises(C.ContractError, match="runnable"):
            BB.BestKnown.from_dict(
                {"tag": "t", "shape": "s", "ms": 1.0, "runnable": 1}
            )


class TestStopStateFields:
    def test_directive_lossless_roundtrip(self):
        stop = BB.StopState(
            should_stop=False,
            reason="stagnation",
            action="continue",
            detail="同层 2 次 NO_GAIN",
            directive="change_route",
            directives=("change_route", "next_candidate"),
            target_level="P1",
            target_language="hip",
        )
        assert stop.validate() == []
        back = BB.StopState.from_dict(json.loads(json.dumps(stop.to_dict())))
        assert back == stop
        assert back.directives == ("change_route", "next_candidate")

    def test_directive_must_be_in_directives(self):
        problems = BB.StopState(
            should_stop=True, reason="budget", action="finish",
            directive="deliver", directives=("sediment",),
        ).validate()
        assert any("不在 directives" in item for item in problems), problems

    def test_bad_directive_and_target_rejected(self):
        problems = BB.StopState(
            directive="Change Route", directives=("Change Route",), target_level="P9"
        ).validate()
        assert any("snake_case" in item for item in problems), problems
        assert any("target_level" in item for item in problems), problems


class TestLedgerSummary:
    def test_counters_must_add_up(self):
        ok = BB.LedgerSummary(
            total=10, rounds=4, accepted=3, rejected=4, inconclusive=2, other=1,
            round_best_ms=0.15, last_ts="2026-12-05T17:47:30",
            path="Plugins/ops/skills/x/runs/loop",
        )
        assert ok.validate() == []
        back = BB.LedgerSummary.from_dict(json.loads(json.dumps(ok.to_dict())))
        assert back == ok
        bad = BB.LedgerSummary(total=10, rounds=1, accepted=1)
        assert any("必须等于 total" in item for item in bad.validate())
        assert any("rounds" in item for item in
                   BB.LedgerSummary(total=2, rounds=3).validate())
        assert any("round_best_ms" in item for item in
                   BB.LedgerSummary(total=1, accepted=1, round_best_ms=-1.0).validate())

    def test_empty_is_valid_and_renders_nothing(self):
        assert BB.LedgerSummary().validate() == []
        assert BB.LedgerSummary().round_best_ms is None


class TestBudgetAndFreshness:
    def test_budget_consistency(self):
        budget = BB.BudgetState(
            budget_s=1800, remain_s=600, remain_ratio=600 / 1800,
            source="OPBENCH_DEADLINE_TS", deadline_ts="2026-12-06T03:00:00",
        )
        assert budget.validate() == []
        back = BB.BudgetState.from_dict(json.loads(json.dumps(budget.to_dict())))
        assert back == budget
        assert any("不能大于 budget_s" in item
                   for item in BB.BudgetState(budget_s=600, remain_s=900).validate())
        assert any("remain_ratio" in item
                   for item in BB.BudgetState(remain_ratio=1.5).validate())
        assert BB.BudgetState(source="未注入").validate() == []

    def test_freshness_limited_to_three_kinds(self):
        for kind in (C.ArtifactKind.PMC, C.ArtifactKind.ISA, C.ArtifactKind.TRACE):
            state = BB.FreshnessState(kind=kind, stale=False, why="指纹一致", n_records=2)
            assert state.validate() == []
            back = BB.FreshnessState.from_dict(json.loads(json.dumps(state.to_dict())))
            assert back == state
        bad = BB.FreshnessState(kind=C.ArtifactKind.SPEC)
        assert any("pmc/isa/trace" in item for item in bad.validate())


# ---------------------------------------------------------------------------
# 3. Blackboard：默认值 / 完整 payload / 非法组合
# ---------------------------------------------------------------------------


def _stage_spec(stage: C.StageId = C.StageId.S4_IMPLEMENT) -> C.StageSpec:
    return C.StageSpec(
        id=stage,
        purpose="按 plan 落地最小改动",
        requires=(C.ArtifactKind.PLAN,),
        tools=("isa_probe",),
        produces=(C.ArtifactKind.IMPL_CODE,),
        gate="s4_implement_gate",
        fallback=C.Fallback(retry_max=1, goto=C.StageId.S2_ROUTE, mark_refuted=True),
        prompt_template="Plugins/ops/prompts/stages/has_candidate.md",
    )


def _full_blackboard() -> BB.Blackboard:
    return BB.Blackboard(
        spec=BB.CardSpec(card="op-moe-layer-l1", shapes=("pub-2048", "pub-4096"), sha256=SHA),
        stage=C.StageId.S4_IMPLEMENT,
        iteration=3,
        evidence={
            C.ArtifactKind.PMC: C.ArtifactRef(
                kind=C.ArtifactKind.PMC, path="runs/pmc/x.json", sha256=SHA,
                producer="pmc_counters",
            ),
        },
        candidates=[
            BB.CandidateState(id="impl-a", level="P2", direction="tiling",
                              status="refuted", refutes=2),
            BB.CandidateState(id="impl-b", direction="unknown-level"),
        ],
        history=[BB.TrialRef(tag="impl-a", decision="ACCEPTED", cand_ms=0.18)],
        best=BB.BestKnown(tag="impl-a", shape="pub-2048", ms=0.18, runnable=True),
        stop=BB.StopState(should_stop=False, reason="stagnation", action="continue",
                          directive="change_route", directives=("change_route",)),
        next_action=C.Action(
            kind="implement", reason="实现 impl-c", stage=C.StageId.S4_IMPLEMENT,
            task_type="implement", requires_artifact=(C.ArtifactKind.PLAN,),
        ),
        ledger=BB.LedgerSummary(
            total=3, rounds=2, accepted=1, rejected=1, inconclusive=0, other=1,
            round_best_ms=0.18, last_ts="2026-12-06T03:00:00",
        ),
        budget=BB.BudgetState(budget_s=1800, remain_s=600, remain_ratio=1 / 3,
                              source="OPBENCH_DEADLINE_TS"),
        freshness={
            C.ArtifactKind.PMC: BB.FreshnessState(
                kind=C.ArtifactKind.PMC, stale=False, why="指纹一致", n_records=1
            ),
        },
        stage_spec=_stage_spec(),
        stage_spec_source="Plugins/ops/pipeline/stage_registry.py",
    )


class TestBlackboardFields:
    def test_default_blackboard_keeps_old_render(self):
        """新字段全默认时渲染与 P0-D 一致（旧快照测试锁的就是这条）。"""
        bb = BB.Blackboard(spec=BB.CardSpec(card="op-empty", shapes=("pub-1",)),
                           stage=C.StageId.S0_INTAKE)
        assert bb.validate() == []
        assert bb.ledger == BB.LedgerSummary()
        assert bb.budget is None and bb.freshness == {} and bb.stage_spec is None
        for view in ("brief", "status", "stage"):
            text = render_view(bb, view)
            assert "账本" not in text
            assert "新鲜度" not in text
            assert len(text.splitlines()) <= BB.VIEW_LINE_LIMITS[view]
        payload = json.loads(json.dumps(bb.to_dict(), ensure_ascii=False))
        assert {"ledger", "budget", "freshness", "stage_spec", "stage_spec_source"} <= set(payload)

    def test_full_payload_roundtrip_and_render(self):
        bb = _full_blackboard()
        assert bb.validate() == [], bb.validate()
        payload = json.loads(json.dumps(bb.to_dict(), ensure_ascii=False))
        back = BB.Blackboard.from_dict(copy.deepcopy(payload))
        assert back == bb
        assert back.to_dict() == bb.to_dict()
        assert back.freshness[C.ArtifactKind.PMC].stale is False
        assert back.best.runnable is True
        assert back.next_action.kind is C.ActionKind.IMPLEMENT
        assert back.next_action.requires_artifact == (C.ArtifactKind.PLAN,)
        assert back.stage_spec.id is C.StageId.S4_IMPLEMENT
        brief = render_view(bb, "brief")
        assert "账本      3 条 / 2 轮" in brief
        assert "新鲜度    pmc✓" in brief
        assert "预算      剩 10 分 00 秒" in brief
        assert "refutes=2" in brief
        assert "level=unknown×1" in brief
        stage = render_view(bb, "stage", stage_spec=None)  # 用 bb.stage_spec（注册表注入）
        assert "出口门        s4_implement_gate" in stage
        assert "契约来源" in stage

    def test_stage_spec_must_match_current_stage(self):
        bb = _full_blackboard()
        bb.stage = C.StageId.S6_SEDIMENT
        problems = bb.validate()
        assert any("stage_spec.id" in item and "不一致" in item for item in problems), problems

    def test_freshness_key_must_match_state_kind(self):
        bb = _full_blackboard()
        bb.freshness[C.ArtifactKind.ISA] = BB.FreshnessState(kind=C.ArtifactKind.PMC)
        problems = bb.validate()
        assert any("kind 与键不一致" in item for item in problems), problems

    def test_legacy_json_without_new_fields_parses(self):
        """旧 JSON（P0-D 五字段时代）必须还能读，新字段拿默认值。"""
        bb = _full_blackboard()
        payload = bb.to_dict()
        for key in ("ledger", "budget", "freshness", "stage_spec", "stage_spec_source"):
            payload.pop(key)
        legacy = BB.Blackboard.from_dict(payload)
        assert legacy.validate() == []
        assert legacy.ledger == BB.LedgerSummary() and legacy.budget is None
        assert legacy.freshness == {} and legacy.stage_spec is None


# ---------------------------------------------------------------------------
# 4. 真实卡：只读投影真的填上了（moe + flash-mla）
# ---------------------------------------------------------------------------

_STATIC = (
    "contract.yaml", "shapes.yaml", "candidates.yaml", "roofline.json",
    "roofline_inputs.json", "knowledge/best_known.json", "baselines/base.json",
)


def _snapshot(card: Path) -> dict:
    out = {}
    for rel in _STATIC:
        path = card / rel
        if path.is_file():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@pytest.mark.parametrize("name", CARDS)
def test_real_card_fills_p2a_fields(name):
    card = _card(name)
    if not (card / "candidates.yaml").is_file():
        pytest.skip("卡不完整：%s" % card)
    before = _snapshot(card)
    bb = S.build_blackboard(card)
    after = _snapshot(card)
    assert before == after, "build_blackboard 改了卡面产物（违反只读契约）"
    assert bb.validate() == [], bb.validate()
    records = S.ledger_records(card)

    # ① 账本摘要：全量、计数闭合、round_best 与账本 ACCEPTED 同源
    ledger = bb.ledger
    assert ledger.total == len(records)
    assert ledger.rounds <= ledger.total
    assert (ledger.accepted + ledger.rejected + ledger.inconclusive + ledger.other
            == ledger.total)
    accepted_ms = S._ledger_summary(card, records).round_best_ms
    assert ledger.round_best_ms == accepted_ms
    assert any(w for w in bb.warnings if "ledger" in w or "账本" in w)

    # ② 新鲜度：只承载已有证据的 pmc/isa/trace，键与 kind 一致
    for kind, state in bb.freshness.items():
        assert isinstance(kind, C.ArtifactKind)
        assert state.kind is kind
        assert isinstance(state.stale, bool)
        assert kind in (C.ArtifactKind.PMC, C.ArtifactKind.ISA, C.ArtifactKind.TRACE)
        assert kind in bb.evidence

    # ③ 冠军可运行性：这两张卡都有 _common.py，必须有判据（True/False 都行）
    assert bb.best is not None
    assert bb.best.runnable in (True, False), bb.best.runnable

    # ④ 候选 level 兼容：缺 level 的承载为 unknown（不再整条丢）
    assert bb.candidates
    assert all(item.level in BB.CANDIDATE_LEVEL_VALUES for item in bb.candidates)
    assert all(isinstance(item.refutes, int) and item.refutes >= 0 for item in bb.candidates)
    assert any(not item.level_known for item in bb.candidates), \
        "这两张卡都有缺 level 的候选，兼容后应承载为 unknown"

    # ⑤ StageSpec：P2-B 注册表在则必须能取到当前 stage 的契约且 id 一致
    if bb.stage_spec is not None:
        assert bb.stage_spec.id is bb.stage
        assert bb.stage_spec_source
    # ⑥ 没注入 plan/stop_decision 时不许编下一步
    assert bb.next_action is None
    assert bb.stop.should_stop is False and bb.stop.action == "continue"

    # ⑦ 渲染契约与 JSON 往返
    for view in ("brief", "status", "stage"):
        text = render_view(bb, view)
        assert len(text.splitlines()) <= BB.VIEW_LINE_LIMITS[view]
    assert BB.Blackboard.from_dict(json.loads(json.dumps(bb.to_dict()))) == bb


# ---------------------------------------------------------------------------
# 5. 对账门槛：unexplained=0 + gap 状态 + 关键 diff 转 match
# ---------------------------------------------------------------------------

#: P1-B 的 12 项缺口 + P2-A 新增的 candidate_level。
_GAP_IDS = {
    "next_action", "budget", "ledger_total", "refutes", "binding_enum",
    "denominator_legacy", "action_kinds", "stage_spec_source", "stop_policy",
    "evidence_freshness", "variant_runnability", "round_best", "candidate_level",
}

#: 枚举单源/level 兼容修好后必须从 explained 转 match 的对账键。
_MUST_BE_MATCH = {
    "roofline.binding_view", "roofline.stored.binding",
    "candidates.ids", "candidates.count",
}


@pytest.mark.parametrize("name", CARDS)
def test_shadow_compare_closed_gaps(name):
    card = _card(name)
    if not (card / "candidates.yaml").is_file():
        pytest.skip("卡不完整：%s" % card)
    rep = S.shadow_compare(card)
    assert rep["ok"] is True
    assert rep["counts"]["unexplained"] == 0
    diffs = {diff["key"]: diff for diff in rep["diffs"]}
    not_matched = {key for key in _MUST_BE_MATCH
                   if key in diffs and diffs[key]["status"] != "match"}
    assert not not_matched, (
        "枚举单源/level 兼容后这些对账键必须转 match：%r"
        % {key: diffs[key] for key in not_matched}
    )
    # 每条非 match 都必须有解释
    for diff in rep["diffs"]:
        if diff["status"] != "match":
            assert diff["explain"].strip(), diff

    # 12 项缺口都有 state + p2（P2-B 接线材料）
    gaps = {gap["id"]: gap for gap in rep["gaps"]}
    assert _GAP_IDS <= set(gaps)
    for gap_id, gap in gaps.items():
        assert gap["state"] in ("closed", "interface", "open"), gap_id
        assert gap.get("p2"), gap_id
    assert sum(gap["state"] == "closed" for gap in gaps.values()) >= 9, \
        "P2-A 应把绝大多数缺口标成 closed：%r" % {k: v["state"] for k, v in gaps.items()}

    # fields 段把新字段直接暴露给 P2-B
    fields = rep["fields"]
    assert fields["ledger"]["total"] == len(S.ledger_records(card))
    assert fields["action_kinds"] == len(C.ActionKind)
    for key in ("budget", "freshness", "best_runnable", "next_action", "stop",
                "candidate_count", "candidate_level_unknown", "candidate_refutes",
                "stage_spec_source"):
        assert key in fields, key


# ---------------------------------------------------------------------------
# 6. plan / stop_decision 注入（P2-B→∞：loop.py 传参的接口约定）
# ---------------------------------------------------------------------------


def test_plan_injection_maps_implement_and_requires():
    card = _card("op-moe-layer-l1")
    plan = {
        "task_type": "implement",
        "action": "implement",
        "reason": "实现 impl-c",
        "cmd": "python3 Plugins/ops/engine/loop.py run impl-c",
        "requires": ["plan", "roofline_snapshot"],
    }
    bb = S.build_blackboard(card, plan=plan)
    assert bb.validate() == []
    assert bb.next_action is not None
    assert bb.next_action.kind is C.ActionKind.IMPLEMENT
    assert bb.next_action.task_type == "implement"
    assert bb.next_action.requires_artifact == (
        C.ArtifactKind.PLAN, C.ArtifactKind.ROOFLINE_SNAPSHOT,
    )
    assert bb.stop.should_stop is False and bb.stop.action == "continue"


def test_stop_decision_injection_is_lossless_and_reconciled():
    card = _card("op-moe-layer-l1")
    decision = {
        "policy": "P1-A/stop-policy-v0",
        "shadow": True,
        "stop": True,
        "reasons": ["achieved"],
        "reason": "achieved",
        "action": "finish",
        "directive": "finish",
        "directives": ["finish"],
        "target": {"level": "P3", "language": "hip"},
        "detail": "达标：achieved_ratio 0.88 ≥ 0.70",
    }
    bb = S.build_blackboard(card, stop_decision=decision)
    assert bb.validate() == []
    assert bb.stop.should_stop is True
    assert bb.stop.reason == "achieved" and bb.stop.action == "finish"
    assert bb.stop.directive == "finish" and bb.stop.directives == ("finish",)
    assert bb.stop.target_level == "P3" and bb.stop.target_language == "hip"
    assert bb.next_action is not None and bb.next_action.kind is C.ActionKind.FINISH

    # 不停但有细粒度动作：directive 不许丢（P1-A 的「不是只 stop」）
    directive = {
        "stop": False, "reason": "stagnation", "action": "continue",
        "directive": "change_route", "directives": ["change_route", "next_candidate"],
        "target": {"level": "P0", "language": ""},
        "detail": "同层连续 2 次 NO_GAIN ⇒ 改路线",
    }
    bb2 = S.build_blackboard(card, stop_decision=directive)
    assert bb2.validate() == []
    assert bb2.stop.should_stop is False and bb2.stop.action == "continue"
    assert bb2.stop.directive == "change_route"
    assert "change_route" in render_view(bb2, "brief")

    # 未知 reason + stop=True → 显式告警并承载为合法枚举（不许抛/不许 none）
    unknown = dict(decision, reason="vibes", reasons=["vibes"])
    bb3 = S.build_blackboard(card, stop_decision=unknown)
    assert bb3.validate() == []
    assert bb3.stop.should_stop is True and bb3.stop.reason != "none"
    assert any("STOP_REASONS" in warning for warning in bb3.warnings)
