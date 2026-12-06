#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-B 验收：scheduler 影子（``pipeline/scheduler.py``，**不接 loop**）。

## 这个文件守什么

scheduler 的任务是「把 Blackboard 变成下一步 stage 决策」，且**只做影子**：
不执行工具、不写文件、不改运行时输出。所以测试分五层：

1. **决策契约**：``next_stage()`` 输出合法（StageId / reasons 单行 / Action
   可校验 / JSON 往返）；同一 Blackboard 两次调用逐字节相同。
2. **纯函数**：``shadow_decision()`` 前后卡面产物指纹不变、``bb`` 不被改、不 print。
3. **与 ``nextstep.plan_next`` 对账**：用两张真实卡（moe / flash-mla）跑 plan_next
   → ``shadow_decision(bb, {"name","plan"})``；每个 diff 必须 ``match`` 或带解释
   （stage 是硬字段：两边指向同一 stage 即为一致）。并锁
   **implement / ab_test / claim 三类 task_type 的映射表**（registry 与
   scheduler 两个方向自洽）。
4. **fallback 契约**：S4 失败（最近 trial=REJECTED）→ S2；S1 口径矛盾
   （有实测但 roofline 缺失/分母 unknown）→ S0 —— 不许原地重试到死。
5. **fail-closed**：缺入口产物 / Blackboard 非法 / 停判成立，都必须显式
   blocked/finish，不许猜一个 stage 继续走。

测试不写死卡内数字（卡是活文档）：真实卡断言全部相对 bb / plan 现算现比。
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import scheduler as SCH  # noqa: E402
from pipeline import shadow  # noqa: E402
from pipeline import stage_registry as SR  # noqa: E402

#: task 要求的「两张卡」：moe（binding=occupancy、多源冠军）+ flash-mla（memory）。
CARDS = ("op-moe-layer-l1", "op-flash-mla")

#: 影子报告必须有的键（task 明确要求 should_advance/blocked/reasons/action）。
REPORT_KEYS = (
    "policy", "shadow", "card", "stage", "next_stage", "task_type", "kind",
    "should_advance", "blocked", "reasons", "action", "gate", "fallback",
    "mapping", "compare",
)

_CACHE: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# fixture：真实卡 + 已算好的 plan（plan_next 要 2–6s，每卡只算一次）
# ---------------------------------------------------------------------------
def _engine(name: str):
    """按路径加载 engine 兄弟模块（与仓库 ``_loader.py`` 同一口径，只读）。"""
    if "_loader" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "_loader", str(ENGINE / "_loader.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["_loader"] = module
        spec.loader.exec_module(module)
    return sys.modules["_loader"].sibling(name)


def _fixture(card_name: str) -> dict:
    if card_name not in _CACHE:
        card = OPS / "skills" / card_name
        if not (card / "roofline.json").is_file() or not (card / "candidates.yaml").is_file():
            pytest.skip("卡不完整：%s" % card)
        nextstep = _engine("nextstep")
        plan = nextstep.plan_next(card)
        bb = shadow.build_blackboard(card, plan=plan)
        _CACHE[card_name] = {"card": card, "plan": plan, "bb": bb}
    return _CACHE[card_name]


_STATIC = (
    "contract.yaml", "shapes.yaml", "candidates.yaml", "roofline.json",
    "roofline_inputs.json", "knowledge/best_known.json", "baselines/base.json",
)


def _snapshot(card: Path) -> dict[str, str]:
    """卡面知识/契约文件指纹（runs/ 会被真臂写，不纳入只读断言）。"""
    return {
        rel: hashlib.sha256((card / rel).read_bytes()).hexdigest()
        for rel in _STATIC if (card / rel).is_file()
    }


def _measured_history() -> list:
    return [BB.TrialRef(tag="impl-a", decision="ACCEPTED", candidate_id="impl-a")]


#: P2-A 给 Blackboard 补了 ``stage_spec``（并与 ``stage`` 做一致性校验），
#: 测试换 stage 时必须同步换 spec —— 否则合成的黑板本身就是非法输入。
_BB_FIELDS = {field.name for field in dataclasses.fields(BB.Blackboard)}


def _with_stage(bb: BB.Blackboard, stage: C.StageId, **changes) -> BB.Blackboard:
    """dataclasses.replace(bb, stage=...) + 同步 stage_spec（P2-A 字段存在时）。"""
    if "stage_spec" in _BB_FIELDS:
        changes.setdefault("stage_spec", SR.by_id(stage))
    return dataclasses.replace(bb, stage=stage, **changes)


def _replace_roofline(bb: BB.Blackboard, **changes):
    assert bb.roofline is not None
    return dataclasses.replace(bb, roofline=dataclasses.replace(bb.roofline, **changes))


# ---------------------------------------------------------------------------
# 1. 决策契约
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("card_name", CARDS)
def test_next_stage_is_valid_and_json_roundtrips(card_name):
    item = _fixture(card_name)
    bb, plan = item["bb"], item["plan"]
    decision = SCH.next_stage(bb)

    assert decision.validate() == [], "scheduler 产出非法决策：%r" % (decision.validate(),)
    assert decision.stage is bb.stage, "stage 必须回显 Blackboard 当前 stage"
    assert decision.gate == SR.by_id(bb.stage).gate
    assert decision.fallback == SR.by_id(bb.stage).fallback.to_dict()
    assert decision.kind in SCH.DECISION_KINDS
    assert isinstance(decision.should_advance, bool) and isinstance(decision.blocked, bool)
    assert not (decision.should_advance and decision.blocked)
    assert decision.reasons and all("\n" not in reason for reason in decision.reasons)
    assert isinstance(decision.action, C.Action)
    assert decision.action.validate() == []
    assert decision.task_type in SR.TOOLS.TASK_STAGE

    payload = decision.to_dict()
    assert payload["policy"] == SCH.POLICY_ID
    text = json.dumps(payload, ensure_ascii=False)
    assert json.loads(text) == payload, "决策必须 JSON 可往返"
    # 纯函数：同输入两次逐字节相同
    assert SCH.next_stage(bb).to_dict() == decision.to_dict()


@pytest.mark.parametrize("card_name", CARDS)
def test_real_card_decision_has_expected_shape(card_name):
    """真实卡的影子结论：性能未达标 → 回 S4；若已达标 → 进 S6。"""
    item = _fixture(card_name)
    bb = item["bb"]
    decision = SCH.next_stage(bb)
    if decision.stage is C.StageId.S5_VERIFY:
        ratio = (float(bb.roofline.achieved_tf) / float(bb.roofline.achievable_tf)
                 if bb.roofline and bb.roofline.achieved_tf and bb.roofline.achievable_tf
                 else None)
        target = SR.achieved_ratio_target()
        assert target is not None
        if ratio is None or ratio + 1e-9 < target:
            assert decision.kind == "back_edge"
            assert decision.next_stage is C.StageId.S4_IMPLEMENT, "未达标必须回 S4（实现侧）"
            assert decision.action.kind is C.ActionKind.FALLBACK
            assert decision.action.payload.get("source") == "gate.back_edge"
        else:
            assert decision.kind == "advance" and decision.next_stage is C.StageId.S6_SEDIMENT
    assert decision.next_stage in tuple(C.StageId)


# ---------------------------------------------------------------------------
# 2. 纯函数 / 影子边界
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("card_name", CARDS)
def test_shadow_decision_is_pure_and_deterministic(card_name, capsys):
    item = _fixture(card_name)
    bb, card, plan = item["bb"], item["card"], item["plan"]
    before_files = _snapshot(card)
    before_bb = bb.to_dict()

    report = SCH.shadow_decision(bb, {"name": card_name, "plan": plan})
    after_files = _snapshot(card)
    after_bb = bb.to_dict()
    captured = capsys.readouterr()

    assert before_files == after_files, "shadow_decision 改了卡面产物（违反只读契约）"
    assert before_bb == after_bb, "shadow_decision 改了 Blackboard（必须纯函数）"
    assert captured.out == "" and captured.err == "", "阶段决策不许 print（影子只返回 dict）"
    assert SCH.shadow_decision(bb, {"name": card_name, "plan": plan}) == report, \
        "同一输入两次 shadow 报告必须相同"


@pytest.mark.parametrize("card_name", CARDS)
def test_shadow_decision_report_contract(card_name):
    item = _fixture(card_name)
    rep = SCH.shadow_decision(item["bb"], {"name": card_name, "plan": item["plan"]})
    missing = [key for key in REPORT_KEYS if key not in rep]
    assert not missing, "影子报告缺字段：%r" % missing
    assert rep["shadow"] is True and rep["policy"] == SCH.POLICY_ID
    assert rep["card"] == card_name
    assert rep["reasons"] and all(isinstance(r, str) and r.strip() for r in rep["reasons"])
    assert isinstance(rep["action"], dict) and rep["action"]["kind"]
    assert isinstance(rep["should_advance"], bool) and isinstance(rep["blocked"], bool)
    json.loads(json.dumps(rep, ensure_ascii=False))  # 报告必须可落盘

    # 没有 plan 的入参也必须是合法报告（影子只算阶段）
    bare = SCH.shadow_decision(item["bb"], card_name)
    assert bare["compare"]["plan_task_type"] is None
    assert bare["compare"]["ok"] is True
    assert bare["reasons"]


# ---------------------------------------------------------------------------
# 3. 与 nextstep.plan_next 对账
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("card_name", CARDS)
def test_compare_plan_explains_every_diff(card_name):
    item = _fixture(card_name)
    rep = SCH.shadow_decision(item["bb"], {"name": card_name, "plan": item["plan"]})
    compare = rep["compare"]

    assert compare["ok"] is True, "对账有没解释的 diff：%r" % (
        [d for d in compare["diffs"] if not d["match"] and not d["explain"]],)
    assert compare["diffs"], "对账必须逐项列出 diff（空表 = 没对比）"
    assert compare["counts"]["match"] + compare["counts"]["explained"] == len(compare["diffs"])
    for diff in compare["diffs"]:
        assert diff["key"] and diff["status"] in ("match", "explained"), diff
        if not diff["match"]:
            assert diff["explain"].strip(), "非 match 的 diff 必须解释：%r" % (diff,)

    # stage 是硬字段：nextstep 映射出的 stage 与 scheduler 建议的 next_stage
    # 应当一致；若卡面数据被其他轨改动导致不一致，必须给出解释（不许静默 diff）。
    stage_diff = next(d for d in compare["diffs"] if d["key"] == "stage")
    if compare["plan_stage"] == compare["scheduler_stage"]:
        assert stage_diff["match"] is True
    else:
        assert stage_diff["explain"].strip(), (
            "stage 对不上且没解释：plan=%r scheduler=%r"
            % (compare["plan_stage"], compare["scheduler_stage"]))
    # 三类 task_type 的映射表必须自洽
    mapping = {row["task_type"]: row for row in rep["mapping"]}
    assert set(mapping) == {"implement", "ab_test", "claim"}
    assert all(row["consistent"] for row in mapping.values()), mapping


@pytest.mark.parametrize("card_name", CARDS)
def test_diff_items_cover_action_and_pending(card_name):
    """diff 必须覆盖「动作层 + 候选数」两类真实差异（否则对账只是走过场）。"""
    item = _fixture(card_name)
    rep = SCH.shadow_decision(item["bb"], {"name": card_name, "plan": item["plan"]})
    diffs = {diff["key"]: diff for diff in rep["compare"]["diffs"]}
    assert {"stage", "task_type", "action.kind", "cmd", "n_pending", "blocked"} <= set(diffs)
    if not diffs["stage"]["match"]:
        assert diffs["stage"]["explain"].strip(), "stage 不一致必须解释"
    # action.kind：nextstep 的 task_type 名 vs scheduler 的控制动作，允许不同但必须解释
    if not diffs["action.kind"]["match"]:
        assert "ActionKind" in diffs["action.kind"]["explain"]
    # n_pending：nextstep 过滤方向/层级，Blackboard 不过滤（差异是已知设计）
    if not diffs["n_pending"]["match"]:
        assert "过滤" in diffs["n_pending"]["explain"]


def test_task_type_mapping_three_classes():
    """task 要求：至少 implement/ab_test/claim 三类 task_type 映射对比。"""
    rows = {row["task_type"]: row for row in SCH.task_type_mapping()}
    expected = {
        "implement": C.StageId.S4_IMPLEMENT,
        "ab_test": C.StageId.S5_VERIFY,
        "claim": C.StageId.S6_SEDIMENT,
    }
    for task_type, stage_id in expected.items():
        row = rows[task_type]
        assert row["consistent"] is True
        assert row["stage"] == stage_id.value
        assert row["scheduler_task_type"] == task_type
        # 两个方向：registry 的 task_type→stage 与 scheduler 的 stage→task_type
        assert SR.stage_by_registry_alias(row["registry_stage"]) is stage_id
        assert SR.task_type_for_stage(stage_id) == task_type


def test_scheduler_task_type_matches_decided_stage():
    """scheduler 输出的 task_type 必须能反查回 next_stage（不是抄一个常量）。"""
    item = _fixture("op-moe-layer-l1")
    decisions = [
        SCH.next_stage(item["bb"]),  # 真实卡：S5→S4（back_edge），task_type=implement
    ]
    # ab_test：S4 出口门通过 → S5
    s4_pass = _with_stage(
        item["bb"], C.StageId.S4_IMPLEMENT,
        candidates=[], history=_measured_history())
    decisions.append(SCH.next_stage(s4_pass))
    # claim：S5 出口门通过（把 achieved 抬到 achievable）→ S6
    s5_pass = _with_stage(
        _replace_roofline(item["bb"], achieved_tf=float(item["bb"].roofline.achievable_tf)),
        C.StageId.S5_VERIFY, candidates=[], history=_measured_history())
    decisions.append(SCH.next_stage(s5_pass))

    got = {decision.task_type: decision for decision in decisions}
    assert set(got) == {"implement", "ab_test", "claim"}, got.keys()
    for task_type, decision in got.items():
        alias = SR.TOOLS.TASK_STAGE[task_type]
        assert SR.stage_by_registry_alias(alias) is decision.next_stage, \
            "%s 的 task_type 反查不到 next_stage=%s" % (task_type, decision.next_stage.value)


# ---------------------------------------------------------------------------
# 4. fallback 契约（S4 失败→S2、S1 口径矛盾→S0）
# ---------------------------------------------------------------------------
def test_s4_failure_falls_back_to_s2():
    bb = _fixture("op-moe-layer-l1")["bb"]
    failed = _with_stage(
        bb, C.StageId.S4_IMPLEMENT,
        candidates=[], history=[BB.TrialRef(tag="impl-x", decision="REJECTED",
                                            candidate_id="impl-x")])
    decision = SCH.next_stage(failed)
    assert decision.kind == "fallback"
    assert decision.next_stage is C.StageId.S2_ROUTE, "S4 实现失败必须回 S2 重路由"
    assert decision.should_advance is False and decision.blocked is False
    assert decision.action.kind is C.ActionKind.FALLBACK
    assert decision.action.payload["source"] == "StageSpec.fallback"
    assert decision.action.payload["mark_refuted"] is True, "失败方向必须记 refuted"
    assert decision.next_stage is SR.BY_ID[C.StageId.S4_IMPLEMENT].fallback.goto


def test_s1_caliber_conflict_falls_back_to_s0():
    bb = _fixture("op-moe-layer-l1")["bb"]
    # 有账本/基线（moe 有），但 roofline 缺失 = 口径没冻结就开始测
    conflict = _with_stage(bb, C.StageId.S1_PROFILE, roofline=None)
    decision = SCH.next_stage(conflict)
    assert decision.kind == "fallback"
    assert decision.next_stage is C.StageId.S0_INTAKE, "S1 口径矛盾必须回 S0"
    assert decision.action.kind is C.ActionKind.FALLBACK
    assert decision.next_stage is SR.BY_ID[C.StageId.S1_PROFILE].fallback.goto

    # 分母 unknown 也算口径矛盾（有数但没有来源）
    unknown = _replace_roofline(bb, denominator_policy="unknown", achievable_tf=None)
    decision = SCH.next_stage(_with_stage(unknown, C.StageId.S1_PROFILE))
    assert decision.kind == "fallback" and decision.next_stage is C.StageId.S0_INTAKE


# ---------------------------------------------------------------------------
# 5. fail-closed（缺入口 / 非法黑板 / 停判）
# ---------------------------------------------------------------------------
def test_missing_requires_blocks_instead_of_guessing():
    bb = _fixture("op-moe-layer-l1")["bb"]
    stripped = _with_stage(
        bb, C.StageId.S5_VERIFY, evidence={}, roofline=None)
    decision = SCH.next_stage(stripped)
    assert decision.blocked is True and decision.kind == "blocked"
    assert decision.should_advance is False
    assert decision.action.kind is C.ActionKind.BLOCKED
    assert "缺入口产物" in decision.reasons[0]
    assert "baseline_receipt" in decision.reasons[0] and "roofline_snapshot" in decision.reasons[0], \
        "reasons 必须点名缺了哪些入口产物：%r" % (decision.reasons,)


def test_invalid_blackboard_is_blocked_not_guessed():
    bb = _fixture("op-moe-layer-l1")["bb"]
    invalid = dataclasses.replace(bb, iteration=-1)
    decision = SCH.next_stage(invalid)
    assert decision.blocked is True and decision.kind == "blocked"
    assert "Blackboard 非法" in decision.reasons[0]
    assert decision.action.kind is C.ActionKind.BLOCKED


def test_stop_decision_finishes():
    bb = _fixture("op-moe-layer-l1")["bb"]
    stopped = dataclasses.replace(
        bb, next_action=None,
        stop=BB.StopState(should_stop=True, reason="achieved",
                          action="finish", detail="性能目标达标"))
    decision = SCH.next_stage(stopped)
    assert decision.kind == "finish"
    assert decision.should_advance is False and decision.blocked is False
    assert decision.action.kind is C.ActionKind.FINISH
    assert "停判" in decision.reasons[0]


def test_stay_decision_uses_stage_tool():
    """出口门未过且没有回边 → 原地继续，action 必须给该 stage 注册过的工具。"""
    bb = _fixture("op-moe-layer-l1")["bb"]
    staying = _with_stage(bb, C.StageId.S3_SELECT_PLAN)
    decision = SCH.next_stage(staying)
    assert decision.kind == "stay"
    assert decision.next_stage is C.StageId.S3_SELECT_PLAN
    assert decision.should_advance is False and decision.blocked is False
    assert decision.action.tool in SR.BY_ID[C.StageId.S3_SELECT_PLAN].tools
    assert decision.action.validate() == []


# ---------------------------------------------------------------------------
# 汇总证据：影子输出（不 print，断言内容；pytest -q 失败时才看得到）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("card_name", CARDS)
def test_shadow_reasons_are_human_readable(card_name):
    """推进/阻塞原因必须可读（给 handoff 抄）：包含 stage id 或 gate id。"""
    item = _fixture(card_name)
    rep = SCH.shadow_decision(item["bb"], {"name": card_name, "plan": item["plan"]})
    text = " ".join(rep["reasons"])
    assert any(token in text for token in ("s4_implement", "s5_verify", "s6_sediment",
                                           "出口门", "性能目标", "停判", "缺入口"))
    if rep["kind"] == "back_edge":
        assert "S4" in text or "s4_implement" in text
