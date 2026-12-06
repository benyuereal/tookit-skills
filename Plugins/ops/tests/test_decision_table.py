#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-B 验收：StateSignature + 决策表 + ``next_task``（**纯新增、不接运行时**）。

## 这个文件守什么

``pipeline/decision.py`` 是 v2 设计（``docs/design/P5-DECISION-TABLE.md``）的
「State → Decision」唯一路由。它必须**纯函数、唯一、可解释**，所以测试分五层：

1. **契约层**：12 类 task 表完整；``StateSignature`` 穷举可 JSON 往返；
   ``GateProblem``/``Task``/``Decision`` 显式拒绝非法输入（不静默）。
2. **签名投影**：用三张真实卡（moe / flash-mla / silu-mul）构造黑板书，
   ``signature(bb)`` 只读、不 print、逐字段可追溯到黑板（不编造）。
3. **决策表穷举**：合法 signature 组合全遍历 → **恰好一个** task、幂等、
   12 类 task 全覆盖；blocked 时 command 必须为空（不许带缺证据的动作发货）。
4. **不变量**：stop 最优先；blocked 不换 task 只挂问题；缺 upstream 必 blocked；
   同签名两次输出一致。
5. **与 ``nextstep.plan_next`` 对账**：每张真实卡比两维（task_type + blocked），
   6 条比较逐条判定 match / explained；explained 必须写清为什么（不许静默 diff）。

说明：卡是活文档，真实卡断言全部**相对黑板现算现比**（不写死 ms/候选数）。
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
DECISION = OPS / "pipeline" / "decision.py"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import decision as D  # noqa: E402
from pipeline import shadow  # noqa: E402

#: task-76 要求的三张真实卡（moe / flash / silu）。
CARDS = ("op-moe-layer-l1", "op-flash-mla", "op-silu-mul")

#: 只读断言用的卡面知识/契约文件（runs/ 会被真臂写，不纳入只读断言）。
STATIC_ARTIFACTS = (
    "contract.yaml",
    "shapes.yaml",
    "candidates.yaml",
    "roofline.json",
    "roofline_inputs.json",
    "knowledge/best_known.json",
    "baselines/base.json",
)

#: 决策表穷举的合法性约束（与 ``decision._inconsistencies`` 同一组硬矛盾；
#: 另加「stop/blocked 互斥」——它们是同一 StopState 的两个分支）。
#: 改决策表/签名语义时这里必须同步，否则穷举基线会漂。
#: 每条 (base, implied)：``implied=true`` 时 ``base`` 必须为 true（否则状态矛盾）。
LEGAL_IMPLIES = (
    ("has_spec", "has_roofline"),
    ("has_spec", "has_baseline"),
    ("has_roofline", "has_impl"),
    ("has_impl", "has_records"),
    ("has_records", "has_verdict"),
    ("has_spec", "has_champion"),
)

#: 合法组合数基线（2^11 里的语义合法子集；改表必须显式改这里并说明）。
LEGAL_SIGNATURE_COUNT = 252


# ---------------------------------------------------------------------------
# fixtures / helpers（真实卡 + plan_next 都只算一次；plan_next 单卡 2–6s）
# ---------------------------------------------------------------------------

_BUILT: dict[str, dict] = {}
_PLAN: dict[str, dict] = {}


def _card(name: str) -> Path:
    return OPS / "skills" / name


def _engine(name: str):
    """按路径加载 engine 兄弟模块（与 test_scheduler_shadow 同一口径，只读）。"""
    if "_loader" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "_loader", str(ENGINE / "_loader.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["_loader"] = module
        spec.loader.exec_module(module)
    return sys.modules["_loader"].sibling(name)


def _fixture(card_name: str) -> dict:
    if card_name not in _BUILT:
        card = _card(card_name)
        if not (card / "roofline.json").is_file() or not (card / "candidates.yaml").is_file():
            pytest.skip("卡不完整：%s" % card)
        bb = shadow.build_blackboard(card)
        _BUILT[card_name] = {"card": card, "bb": bb}
    return _BUILT[card_name]


def _plan(card_name: str) -> dict:
    if card_name not in _PLAN:
        _PLAN[card_name] = _engine("nextstep").plan_next(_card(card_name))
    return _PLAN[card_name]


def _snapshot(card: Path) -> dict[str, str]:
    return {
        rel: hashlib.sha256((card / rel).read_bytes()).hexdigest()
        for rel in STATIC_ARTIFACTS
        if (card / rel).is_file()
    }


def _sig(**flags: bool) -> D.StateSignature:
    """按关键字构造签名（缺省 False）；非 booleans 会被 StateSignature 拒。"""
    return D.StateSignature(**flags)


def _legal_signatures() -> list[D.StateSignature]:
    out: list[D.StateSignature] = []
    for combo in itertools.product([False, True], repeat=len(D.SIGNATURE_FIELDS)):
        sig = D.StateSignature(**dict(zip(D.SIGNATURE_FIELDS, combo)))
        if sig.stopped and sig.blocked:
            continue
        if any(getattr(sig, implied) and not getattr(sig, base)
               for base, implied in LEGAL_IMPLIES):
            continue
        out.append(sig)
    return out


def _upstream_satisfied(task: D.Task, sig: D.StateSignature) -> bool:
    for kind in task.upstream:
        predicate = D._ARTIFACT_PREDICATE.get(kind)
        if predicate is not None and not getattr(sig, predicate):
            return False
    return all(getattr(sig, predicate) for predicate in task.requires)


# ---------------------------------------------------------------------------
# 1. 契约层：12 task 表 / 序列化 / 非法输入显式拒绝
# ---------------------------------------------------------------------------


def test_canonical_task_table_complete():
    assert len(D.CANONICAL_TASKS) == 12
    assert len(set(D.CANONICAL_TASKS)) == 12
    assert set(D.CANONICAL_TASKS) == {
        "card", "analyze", "direction", "implement", "ab_test", "ablate",
        "isa", "paired", "claim", "promote", "deliver", "sediment",
    }
    assert set(D.TASK_PHASES) == set(D.CANONICAL_TASKS)
    assert set(D.DEFAULT_TASKS) == set(D.CANONICAL_TASKS)

    for name, task in D.DEFAULT_TASKS.items():
        assert isinstance(task, D.Task) and task.task_type == name
        assert task.phase == D.TASK_PHASES[name]
        assert task.purpose and task.command
        assert all(isinstance(kind, C.ArtifactKind) for kind in task.upstream)
        assert all(isinstance(kind, C.ArtifactKind) for kind in task.downstream)
        assert task.retry_hint, "每个 task 必须有可执行的 retry_hint"


def test_canonical_tasks_match_nextstep_and_action_kinds():
    """决策表的 12 个名字必须与 nextstep/契约层同源（防第二套词表）。"""
    nextstep = _engine("nextstep")
    assert tuple(nextstep.TASK_TYPES) == D.CANONICAL_TASKS
    for name in D.CANONICAL_TASKS:
        assert C.action_kind_for_task(name) is not None, name


def test_state_signature_json_roundtrip_and_strict_validation():
    sig = _sig(has_spec=True, has_roofline=True, blocked=True)
    payload = sig.to_dict()
    assert list(payload) == list(D.SIGNATURE_FIELDS)
    assert D.StateSignature.from_dict(payload) == sig
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload

    with pytest.raises(C.ContractError):
        D.StateSignature(has_spec=1)  # 非 bool 必须拒绝（不静默转 True）
    with pytest.raises(C.ContractError):
        D.StateSignature.from_dict(dict(payload, has_spec="true"))
    with pytest.raises(C.ContractError):
        D.StateSignature.from_dict({"unknown_flag": True})


def test_gate_problem_task_decision_reject_bad_input():
    problem = D.GateProblem(rule_id="upstream.has_impl", how_to_satisfy="先实现")
    assert json.loads(json.dumps(problem.to_dict()))["rule_id"] == "upstream.has_impl"
    with pytest.raises(C.ContractError):
        D.GateProblem(rule_id="")
    with pytest.raises(C.ContractError):
        D.GateProblem(rule_id="x", severity="fatal")

    with pytest.raises(C.ContractError):
        D.Task(task_type="not_a_task")
    with pytest.raises(C.ContractError):
        D.Task(task_type="card", requires=("has_nothing",))

    task = D.DEFAULT_TASKS["implement"]
    with pytest.raises(C.ContractError):
        D.Decision(task=task)  # reasons 不能为空
    with pytest.raises(C.ContractError):
        D.Decision(task=task, reasons=("ok",), blocked=(problem,), command="run")  # blocked 带命令
    decision = D.Decision(task=task, reasons=("有候选但无实现 ⇒ implement",))
    assert decision.actionable is True and decision.action_kind == "implement"
    assert json.loads(json.dumps(decision.to_json(), ensure_ascii=False))["task_type"] == "implement"


def test_decision_to_action_contract():
    """FIX1（P5-F 报告 S2）：Decision → contracts.Action 投影，blocked 进契约字段。"""
    bb = _fixture("op-moe-layer-l1")["bb"]
    decision = D.next_task(bb)
    action = decision.to_action()

    assert isinstance(action, C.Action)
    assert action.kind.value == decision.action_kind
    assert action.task_type == decision.task.task_type
    assert action.command == decision.command
    assert action.requires_artifact == decision.task.upstream
    assert action.blocked == decision.blocked == ()

    # blocked 分支：明细必须完整进 Action.blocked（render 任务卡直接消费）
    blocked_stop = BB.StopState(
        should_stop=True, reason="blocked", action="blocked", detail="GPU 被外部负载占满"
    )
    blocked = D.next_task(dataclasses.replace(bb, stop=blocked_stop))
    blocked_action = blocked.to_action()
    assert blocked_action.kind is C.ActionKind.BLOCKED
    assert blocked_action.command == ""
    assert blocked_action.blocked == blocked.blocked
    assert all(isinstance(problem, C.GateProblem) for problem in blocked_action.blocked)
    payload = json.loads(json.dumps(blocked_action.to_dict(), ensure_ascii=False))
    assert payload["blocked"][0]["rule_id"] == "state.blocked"
    assert payload["blocked"][0]["how_to_satisfy"]


# ---------------------------------------------------------------------------
# 2. 签名投影：真实卡（只读 / 可追溯 / 不 print / 不编造）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", CARDS)
def test_signature_real_cards_traceable_and_readonly(name, capsys):
    item = _fixture(name)
    card, bb = item["card"], item["bb"]
    before = _snapshot(card)
    before_state = json.dumps(bb.to_dict(), ensure_ascii=False, sort_keys=True)

    sig = D.signature(bb)
    decision = D.next_task(bb)
    captured = capsys.readouterr()

    # 只读：卡面知识文件 + 黑板都不许被改；不 print（纯函数条目）
    assert _snapshot(card) == before, "signature/next_task 改了卡面文件（违反只读契约）"
    assert json.dumps(bb.to_dict(), ensure_ascii=False, sort_keys=True) == before_state
    assert captured.out == "" and captured.err == "", "纯函数 print 了东西：%r" % (
        (captured.out, captured.err),)

    # 逐字段可追溯到黑板（不编造）
    assert sig.has_spec == (not bb.spec.validate() and bool(bb.spec.sha256))
    assert sig.has_roofline == (
        bb.roofline is not None or C.ArtifactKind.ROOFLINE_SNAPSHOT in bb.evidence
    )
    assert sig.has_pending_candidates == any(
        item.status in D.PENDING_CANDIDATE_STATUSES for item in bb.candidates
    )
    assert sig.has_impl == (
        C.ArtifactKind.IMPL_CODE in bb.evidence or C.ArtifactKind.BUILD in bb.evidence
    )
    assert sig.has_champion == (bb.best is not None)
    assert sig.has_records == (bb.ledger.total > 0 or bool(bb.history))
    assert sig.stopped == (bb.stop.should_stop and bb.stop.action != "blocked")
    assert sig.blocked == bool(D._blockers(D._raw_signature(bb), bb.stop))

    # 真实卡当前是「可推进」状态：有卡面/画像/候选/冠军，没有实现
    assert sig.has_spec is True and sig.has_roofline is True
    assert sig.has_impl is False and sig.has_isa is True
    assert sig.blocked is False and sig.stopped is False

    # decision 契约
    assert decision.task_type in D.CANONICAL_TASKS
    assert decision.blocked == ()
    assert decision.command and card.name in decision.command.replace("/", " ")
    assert all(isinstance(reason, str) and reason.strip() and "\n" not in reason
               for reason in decision.reasons)
    assert D.next_task(bb) == decision, "同一黑板两次决策不一致（非纯函数）"


def test_signature_blocked_derived_from_stop_and_inconsistency():
    bb = _fixture("op-moe-layer-l1")["bb"]

    # ① 显式判 blocked：stop.action=blocked（StopState 校验要求 should_stop=True）
    blocked_stop = BB.StopState(
        should_stop=True, reason="blocked", action="blocked", detail="GPU 被外部负载占满"
    )
    blocked_bb = dataclasses.replace(bb, stop=blocked_stop)
    assert blocked_bb.validate() == []
    sig = D.signature(blocked_bb)
    assert sig.blocked is True and sig.stopped is False
    decision = D.next_task(blocked_bb)
    assert decision.blocked and decision.command == ""
    assert any(problem.rule_id == "state.blocked" for problem in decision.blocked)

    # ② 状态自相矛盾：有账本记录但没有实现证据 ⇒ blocked（records_without_impl）
    ledger = BB.LedgerSummary(total=3, rounds=1, other=3)
    inconsistent_bb = dataclasses.replace(bb, ledger=ledger)
    assert inconsistent_bb.validate() == []
    sig2 = D.signature(inconsistent_bb)
    assert sig2.blocked is True
    decision2 = D.next_task(inconsistent_bb)
    rule_ids = {problem.rule_id for problem in decision2.blocked}
    assert "state.records_without_impl" in rule_ids, rule_ids
    assert decision2.command == ""

    # ③ 已达标判停（finish）：stop 最优先 ⇒ deliver，blocked 为空
    finish_stop = BB.StopState(should_stop=True, reason="achieved", action="finish")
    finish_bb = dataclasses.replace(bb, stop=finish_stop)
    assert finish_bb.validate() == []
    decision3 = D.next_task(finish_bb)
    assert decision3.task_type == "deliver" and decision3.blocked == ()
    assert "判停" in decision3.retry_hint


# ---------------------------------------------------------------------------
# 3. 决策表穷举：唯一 task / 幂等 / 12 类全覆盖 / blocked 必空命令
# ---------------------------------------------------------------------------


def test_exhaustive_legal_signatures_route_unique_and_idempotent():
    legal = _legal_signatures()
    assert len(legal) == LEGAL_SIGNATURE_COUNT, (
        "合法签名基数变了：%d（期望 %d）—— 改签名语义/合法性约束必须同步本测试"
        % (len(legal), LEGAL_SIGNATURE_COUNT))
    seen_tasks: set[str] = set()
    mapping: dict[tuple, str] = {}
    for sig in legal:
        first = D.next_task(sig)
        second = D.next_task(sig)
        assert first == second, "同一签名两次输出不一致（非纯函数）：%r" % (sig,)
        assert first.task_type in D.CANONICAL_TASKS, first.task_type
        assert first.task is D.DEFAULT_TASKS[first.task_type]
        assert first.reasons and all("\n" not in reason for reason in first.reasons)
        assert json.loads(json.dumps(first.to_json(), ensure_ascii=False))["task_type"] \
            == first.task_type
        if first.blocked:
            assert first.command == "", "blocked 却给了 command：%r" % (first.to_json(),)
            assert first.actionable is False and first.action_kind == "blocked"
            assert all(problem.how_to_satisfy for problem in first.blocked), \
                "blocked 项必须给 how_to_satisfy"
        else:
            assert first.command and first.actionable is True
        key = tuple(getattr(sig, name) for name in D.SIGNATURE_FIELDS)
        mapping[key] = first.task_type
        seen_tasks.add(first.task_type)

    assert len(mapping) == len(legal)
    assert seen_tasks == set(D.CANONICAL_TASKS), (
        "决策表覆盖不全：缺 %r" % (set(D.CANONICAL_TASKS) - seen_tasks,))


# ---------------------------------------------------------------------------
# 4. 不变量：stop 最优先 / blocked 不换 task / 缺 upstream 必 blocked
# ---------------------------------------------------------------------------


def test_invariant_stop_beats_everything():
    legal = _legal_signatures()
    stopped = [sig for sig in legal if sig.stopped]
    assert stopped, "合法组合里必须有 stopped 分支"
    for sig in stopped:
        decision = D.next_task(sig)
        assert decision.task_type == "deliver", "stop 必须最优先：%r" % (sig,)
        assert decision.blocked == (), "stop 优先于 blocked/upstream：%r" % (sig,)
        assert decision.actionable is True
    # 最极端：什么都没有但已判停，仍然只能 deliver（收尾动作不被证据卡死）
    nothing = _sig(stopped=True)
    assert D.next_task(nothing).task_type == "deliver"


def test_invariant_blocked_does_not_reroute():
    legal = _legal_signatures()
    blocked = [sig for sig in legal if sig.blocked and not sig.stopped]
    assert blocked, "合法组合里必须有 blocked 分支"
    for sig in blocked:
        decision = D.next_task(sig)
        assert decision.blocked, "blocked=true 必须带 GateProblem：%r" % (sig,)
        assert decision.command == ""
        assert decision.action_kind == "blocked"
        # blocked 只挂问题、不换 task：与「同一签名去掉 blocked」路由结果相同
        unblocked = D.next_task(dataclasses.replace(sig, blocked=False))
        assert decision.task_type == unblocked.task_type, (
            "blocked 改了路由：%r vs %r" % (decision.task_type, unblocked.task_type))
    assert D.next_task(_sig(blocked=True)).task_type == "card"


def test_invariant_missing_upstream_must_block():
    legal = _legal_signatures()
    upstream_gaps = 0
    for sig in legal:
        if sig.stopped:
            continue  # stop 最优先：收尾不要求 upstream（见 test_invariant_stop）
        decision = D.next_task(sig)
        if decision.blocked:
            if not sig.blocked:
                # 非显式 blocked ⇒ 必须是 upstream 缺口，且 rule_id 以 upstream. 开头
                assert all(problem.rule_id.startswith("upstream.")
                           for problem in decision.blocked), decision.blocked
                upstream_gaps += 1
            continue
        assert _upstream_satisfied(decision.task, sig), (
            "缺 upstream 却没有 blocked：sig=%r task=%r" % (sig, decision.task_type))
    assert upstream_gaps > 0, "穷举里必须至少出现一次「缺 upstream 必 blocked」"

    # 具体构造：实现已存在但候选已耗尽（PLAN 谓词不成立）⇒ ab_test 必须 blocked
    gap = _sig(
        has_spec=True, has_roofline=True, has_impl=True, has_isa=True,
        has_pending_candidates=False, has_records=False,
    )
    decision = D.next_task(gap)
    assert decision.task_type == "ab_test"
    assert gap.blocked is False
    assert decision.blocked
    rule_ids = [problem.rule_id for problem in decision.blocked]
    assert "upstream.has_pending_candidates" in rule_ids, rule_ids
    assert decision.blocked[0].how_to_satisfy


# ---------------------------------------------------------------------------
# 5. 注入：stop_policy（P1-A）与 tasks（P5-A TaskSpec）
# ---------------------------------------------------------------------------


def test_stop_policy_injection_overrides_blackboard_stop():
    bb = _fixture("op-flash-mla")["bb"]
    baseline = D.next_task(bb)

    stopped = D.next_task(
        bb, stop_policy=lambda _bb: {"stop": True, "reason": "budget",
                                     "action": "finish", "reasons": ["budget"]})
    assert stopped.task_type == "deliver" and stopped.blocked == ()
    assert "判停" in stopped.retry_hint

    blocked = D.next_task(
        bb, stop_policy=lambda _bb: {"stop": True, "action": "blocked",
                                     "reasons": ["blocked"]})
    assert blocked.blocked and blocked.command == ""
    assert blocked.action_kind == "blocked"

    continuing = D.next_task(
        bb, stop_policy=lambda _bb: {"stop": False, "action": "continue",
                                     "reasons": ["none"]})
    assert continuing.task_type == baseline.task_type

    with pytest.raises(TypeError):
        D.next_task(bb, stop_policy=lambda _bb: "stop")


def test_tasks_injection_uses_p5a_contracts():
    bb = _fixture("op-moe-layer-l1")["bb"]
    customized = dict(D.DEFAULT_TASKS)
    customized["implement"] = dataclasses.replace(
        D.DEFAULT_TASKS["implement"],
        command="bash kernels/build.sh && make -C {card} impl",
        phase="implement",
    )
    decision = D.next_task(bb, tasks=customized)
    assert decision.task_type == "implement"
    assert decision.command.startswith("bash kernels/build.sh")
    assert bb.spec.path in decision.command

    # duck-typed TaskSpec（P5-A 的字段形态）也能注入
    class _FakeSpec:
        task_type = "card"
        phase = "intake"
        purpose = "fake"
        upstream = ()
        downstream = (C.ArtifactKind.SPEC,)
        requires = ()
        command = "python3 -I fake.py -C {card}"
        retry_hint = "retry"

    from collections.abc import Mapping

    class _FakeMapping(Mapping):
        def __init__(self):
            self._items = dict(D.DEFAULT_TASKS)
            self._items["card"] = _FakeSpec()

        def __getitem__(self, key):
            return self._items[key]

        def __iter__(self):
            return iter(self._items)

        def __len__(self):
            return len(self._items)

    no_spec = _sig()
    injected = D.next_task(no_spec, tasks=_FakeMapping())
    assert injected.task_type == "card"
    assert injected.command == "python3 -I fake.py -C <card>"

    with pytest.raises(C.ContractError):
        D.next_task(bb, tasks={k: v for k, v in D.DEFAULT_TASKS.items() if k != "card"})
    bad = dict(D.DEFAULT_TASKS, not_a_task=D.DEFAULT_TASKS["card"])
    with pytest.raises(C.ContractError):
        D.next_task(bb, tasks=bad)


# ---------------------------------------------------------------------------
# 6. 与 nextstep.plan_next 对账（3 卡 × 2 维 = 6 条比较）
# ---------------------------------------------------------------------------

#: 对账期望：task_type 维（blocked 维三卡都 match：两边都无 blocked）。
#: ``explained`` 必须写清为什么不同（v2 的 12 类 task 里没有 fix）。
EXPECTED_TASK_DIFF: dict[str, tuple[str, str, str]] = {
    # card: (我们的 task_type, nextstep 的 task_type, status/explain)
    "op-moe-layer-l1": ("implement", "implement", "match"),
    "op-flash-mla": ("implement", "implement", "match"),
    "op-silu-mul": (
        "implement",
        "fix",
        "explained：nextstep 的 fix 是「预检可修」异常分支，v2 的 12 类 TaskSpec "
        "没有 fix；该问题在 v2 由 GateProblem/blocked 表达（P4-C 接真实问题后由 "
        "next_task 的 blocked[] 返回），11 个签名字段里看不到预检细节。",
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", CARDS)
def test_reconcile_task_type_with_nextstep(name):
    item = _fixture(name)
    decision = D.next_task(item["bb"])
    plan = _plan(name)
    plan_task = str(plan.get("task_type") or plan.get("action") or "")
    expected, plan_expected, status = EXPECTED_TASK_DIFF[name]

    assert decision.task_type == expected, (
        "%s 的决策变了：ours=%r expected=%r" % (name, decision.task_type, expected))
    assert plan_task == plan_expected, (
        "%s 的 nextstep.plan_next 变了：plan=%r expected=%r（卡数据被改动？）"
        % (name, plan_task, plan_expected))
    if status == "match":
        assert decision.task_type == plan_task
    else:
        assert status.startswith("explained") and len(status) > len("explained")
        assert decision.task_type != plan_task


@pytest.mark.slow
def test_reconcile_six_comparisons_counts():
    """6 条比较（3 卡 × task_type/blocked 两维）：至少 4 match，其余必须 explained。"""
    rows: list[dict] = []
    for name in CARDS:
        item = _fixture(name)
        decision = D.next_task(item["bb"])
        plan = _plan(name)
        plan_task = str(plan.get("task_type") or plan.get("action") or "")
        ours_blocked = [problem.rule_id for problem in decision.blocked]
        plan_blocked = [str(item) for item in (plan.get("blocked_by") or [])]
        rows.append({
            "card": name,
            "key": "task_type",
            "ours": decision.task_type,
            "plan": plan_task,
            "status": "match" if decision.task_type == plan_task else "explained",
            "explain": "" if decision.task_type == plan_task
            else EXPECTED_TASK_DIFF[name][2],
        })
        rows.append({
            "card": name,
            "key": "blocked",
            "ours": ours_blocked,
            "plan": plan_blocked,
            "status": "match" if (not ours_blocked) == (not plan_blocked) else "explained",
            "explain": "" if (not ours_blocked) == (not plan_blocked) else (
                "blocked 口径不同：nextstep 的 blocked_by 是任务不可达的补上游操作，"
                "Decision.blocked 是 GateProblem(rule_id/how_to_satisfy)"),
        })

    assert len(rows) == 6, "对账必须 6 条（3 卡 × 2 维）"
    matched = [row for row in rows if row["status"] == "match"]
    explained = [row for row in rows if row["status"] == "explained"]
    assert len(matched) >= 4, "match 少于 4 条：%r" % (rows,)
    assert len(explained) <= 2, "explained 多于 2 条：%r" % (rows,)
    assert len(matched) + len(explained) == 6
    for row in explained:
        assert row["explain"].strip(), "不一致但没解释：%r" % (row,)
    # 当前基线：5 match / 1 explained（silu 的 fix vs implement）
    assert len(matched) == 5 and len(explained) == 1, rows


# ---------------------------------------------------------------------------
# 7. 静态护栏：decision.py 不许 import engine / 不许 print / 不许 I-O
# ---------------------------------------------------------------------------


def test_decision_module_is_pure_by_ast():
    tree = ast.parse(DECISION.read_text(encoding="utf-8"))
    forbidden_modules = {"engine", "os", "subprocess", "shutil", "socket"}
    forbidden_calls = {"print", "open", "exec", "eval", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            assert module not in forbidden_modules, node.module
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls, node.func.id
