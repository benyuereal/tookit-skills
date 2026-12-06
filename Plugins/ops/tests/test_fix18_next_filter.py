#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIX18：`next` 不得派**已判死**的候选；`gate.run_target` 的 rule_id 拆分。

## 背景（attempt-69 真实卡实测）

`loop.py next` 的唯一动作是 `implement p4-precision-drop`（expect −200%），
而 `candidates.yaml:refuted` 里早有一条同 id 的方向级判死：

    - id: p4-precision-drop
      kind: direction
      direction: precision-drop
      reason: 契约直接排除…fp8-e4m3 rel_err 2.18% > rtol 0.02 …

即 contract 已经把这个方向排除了（fp8 量化误差越界），agent 照 `next` 去写实现
= 白烧一次 GPU 轮次。`run` 有 refuted 判死门（FIX12），**但 `next` 的候选选择
只看 `escalation.sealed_direction_ids`（exhausted/refutes≥2）** —— 方向没封
（refutes=1）但候选本身被判死时，`next` 照样点名它。

同时 `gate.run_target` 一个 rule_id 承担了两件事：
  · 「强制 HIP 通道未完成 ⇒ 会被语言门拒」—— 该解**语言**（gate.language）；
  · 「重测 champion 不产生新结论」       —— 该换**新候选**（champion_remeasure）。
agent 拿到同一个 rule_id 分不清该解哪条。

## 本文件锁住的契约

1. `plan/refuted.py` 的判死索引**复用 FIX12 判据**（`refuted_verdicts` /
   `direction_refuted_index`），自己不加阈值：
   * 方向级条目点名本候选 + 无 change_scope → 判死（fail-closed）；
   * 同方向**新**候选（id 不同 / change_scope 不同）→ 放行（FIX12 语义，不许回退）；
   * `reason` 为空 → 不是判据（FIX12 的 attempt-67 结论）；
2. **真实 moe 卡数据**：`p4-precision-drop` 不再进 `next` 的可执行动作；
3. 队列被 refuted 清空 → 输出「候选池耗尽 … op-constrain … 新登记」，不再硬塞；
4. `task_type=implement` 只收 `status=pending/todo` 且未 refuted 的候选；
5. `run_target_problems` 返回 `(rule_id, 文案)`：语言门→`gate.language`、
   重测冠军→`gate.run_target.champion_remeasure`、目标选择→`gate.run_target`，
   且两条文案各带自己的 `how_to_satisfy`（`plan/blocked.py::RULES`）。

## 边界

- 只测判据与 next 的候选选择；**不跑 bench / 不碰 GPU / 不改仓库卡数据**
  （真实卡只读；需要「队列耗尽」形态时把卡复制到 tmp 再裁 candidates）。
- `MEMORY_WRITE=False`（与全仓测试同一纪律）。
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
OPS = REPO / "Plugins" / "ops"
HOOKS = OPS / "hooks"
SCRIPTS = REPO / "scripts"
MOE = OPS / "skills" / "op-moe-layer-l1"

# `plan/refuted.py` 用包内绝对导入（`from plan.common import _load`，见
# engine/plan/__init__.py 的导入约定）—— 直接按路径加载它之前，必须先让
# `plan` 包在 sys.path 上，否则 ModuleNotFoundError。
for _p in (str(ENGINE), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ns():
    """`engine/nextstep.py` 门面（plan 包 + loop 判据一起加载）。"""
    mod = _load("_fix18_nextstep", ENGINE / "nextstep.py")
    try:
        _load("_fix18_loop", ENGINE / "loop.py").MEMORY_WRITE = False
    except Exception:                                    # noqa: BLE001
        pass
    return mod


@pytest.fixture(scope="module")
def refuted_mod():
    return _load("_fix18_plan_refuted", ENGINE / "plan" / "refuted.py")


def _moe_doc():
    return yaml.safe_load((MOE / "candidates.yaml").read_text(encoding="utf-8"))


def _pend(doc):
    return [c for c in (doc.get("candidates") or [])
            if isinstance(c, dict)
            and str(c.get("status", "pending")) in ("pending", "todo", "proposed")]


def _copy_card(tmp_path, name="op-moe-layer-l1"):
    dst = tmp_path / name
    shutil.copytree(MOE, dst, symlinks=True,
                    ignore=shutil.ignore_patterns(
                        "runs", "__pycache__", "*.pyc", ".pytest_cache", ".DS_Store"))
    return dst


# ===================================================== 1. 判死索引（复用 FIX12）
def test_real_moe_card_marks_p4_precision_drop_dead(refuted_mod):
    """**真实卡数据**：p4-precision-drop 必须进判死集合（attempt-69 的原样）。"""
    doc = _moe_doc()
    dead = refuted_mod.refuted_candidate_index(doc, _pend(doc))
    assert "p4-precision-drop" in dead, (
        "p4-precision-drop 已由 refuted 段（kind=direction, reason=契约直接排除）"
        "判死，判死索引必须看见它：%r" % sorted(dead))
    why = dead["p4-precision-drop"]
    assert "precision-drop" in why
    assert "refuted" in why or "判死" in why


def test_real_moe_card_does_not_kill_new_candidates_of_open_directions(refuted_mod):
    """FIX12 语义不许回退：同方向**新**候选不能被这条过滤误杀。

    用**真实卡**里方向 open、但同方向在 refuted 段有条目的候选（impl-stg3 的
    direction=barrier-width 有 p2-barrier-width 判死；impl-bm64 的 direction=
    structure-residency 有方向级条目）—— 它们 id 不与 refuted 条目同名 ⇒ 放行。
    """
    doc = _moe_doc()
    dead = refuted_mod.refuted_candidate_index(doc, _pend(doc))
    for cid in ("impl-fastmath", "impl-stg3", "impl-bm64", "impl-w16",
                "impl-kpack", "baseline-ref"):
        assert cid not in dead, (
            "%s 不是 refuted 段点名的候选（impl-gate32 那类同方向新候选），"
            "不许被判死：%r" % (cid, dead.get(cid)))
    # 同方向但**新 id** 的合成候选也必须放行（机械守住判据形态）
    doc2 = {"directions": [{"id": "precision-drop", "status": "open", "refutes": 1}],
            "candidates": [{"id": "p4-precision-drop-2", "status": "pending",
                            "direction": "precision-drop",
                            "change_scope": "改用 int8 + per-row scale"}],
            "refuted": [{"id": "p4-precision-drop", "kind": "direction",
                         "direction": "precision-drop",
                         "reason": "fp8 rel_err 2.18% > rtol 0.02"}]}
    assert refuted_mod.refuted_candidate_index(doc2, doc2["candidates"]) == {}, (
        "同方向新 id 的候选被误杀 —— 这是 FIX12 修掉的 impl-gate32 误判，不许回退")


def test_direction_level_entry_naming_other_candidate_only_caveats(refuted_mod):
    """方向级条目的 id ≠ 本候选 id ⇒ 放行（FIX12 修掉的 impl-gate32 误判）。"""
    doc = {"directions": [{"id": "grid-tail", "status": "open", "refutes": 1}],
           "candidates": [{"id": "impl-gate32", "status": "pending",
                           "direction": "grid-tail",
                           "change_scope": "只把 gate_route 的 BM 16 改 32"}],
           "refuted": [{"id": "p2-grid-tail", "kind": "direction",
                        "direction": "grid-tail", "reason": "无尾波"}]}
    dead = refuted_mod.refuted_candidate_index(doc, doc["candidates"])
    assert dead == {}, dead


def test_empty_reason_entry_is_not_a_verdict(refuted_mod):
    """reason 为空 = 不是判据（attempt-67 的 YAML 落错段，FIX12 已裁定）。"""
    doc = {"directions": [{"id": "precision-drop", "status": "open", "refutes": 1}],
           "candidates": [{"id": "p4-x", "status": "pending",
                           "direction": "precision-drop"}],
           "refuted": [{"id": "p4-x", "kind": "direction",
                        "direction": "precision-drop"}]}
    assert refuted_mod.refuted_candidate_index(doc, doc["candidates"]) == {}


def test_impl_level_refuted_is_dead(refuted_mod):
    doc = {"directions": [{"id": "d1", "status": "open", "refutes": 0}],
           "candidates": [{"id": "impl-bad", "status": "pending", "direction": "d1"}],
           "refuted": [{"id": "impl-bad", "kind": "impl", "direction": "d1",
                        "reason": "连挂 3 次：编译失败"}]}
    dead = refuted_mod.refuted_candidate_index(doc, doc["candidates"])
    assert "impl-bad" in dead and "编译失败" in dead["impl-bad"]


# ===================================================== 2. next 不派已死候选
def test_next_on_real_moe_card_never_implements_p4_precision_drop(ns):
    """**真实卡数据**：`p4-precision-drop` 不得出现在 next 的动作里（attempt-69）。"""
    plan = ns.plan_next(MOE)
    blob = json.dumps(plan, ensure_ascii=False)
    det = plan.get("detail") or {}
    assert det.get("tag") != "p4-precision-drop"
    assert det.get("variant") != "p4-precision-drop"
    assert "implement p4-precision-drop" not in (plan.get("cmd") or "")
    # 判死候选的任何字段都不该出现在「下一步要做什么」的顶层动作里
    assert (plan.get("task_type") or "") in (
        "implement", "ab_test", "direction", "stop", "card", "analyze",
        "ablate", "isa", "paired", "claim", "promote", "deliver", "sediment",
        "fix"), plan.get("task_type")
    assert "p4-precision-drop" not in str(plan.get("reason") or ""), (
        "next 的理由里还点名了已判死候选：%r" % plan.get("reason"))
    assert "p4-precision-drop" not in (plan.get("cmd") or ""), blob[:400]


def test_pending_implement_actions_exclude_refuted(ns, refuted_mod):
    """`plan_implement` 的待实现队列（ctx.todo）里没有判死候选。"""
    from plan.context import _PlanCtx, _prepare_candidates   # noqa: F401
    ctx = _PlanCtx(MOE)
    _prepare_candidates(ctx)
    ids = [str(c.get("id")) for c in (ctx.pending + ctx.proposed)]
    assert "p4-precision-drop" not in ids, ids
    assert "p4-precision-drop" in (ctx.refuted_dead or {}), ctx.refuted_dead


def test_pool_exhausted_note_when_queue_emptied(tmp_path, ns):
    """队列里的候选**全部**被判死 → 输出「候选池耗尽」，不再硬塞已死候选。"""
    card = _copy_card(tmp_path)
    doc = _moe_doc()
    # 只留 p4-precision-drop（它已被 refuted 判死）→ 过滤后队列空。
    doc["candidates"] = [c for c in doc["candidates"]
                         if isinstance(c, dict) and c.get("id") == "p4-precision-drop"]
    doc["refuted"] = [r for r in (doc.get("refuted") or [])
                      if isinstance(r, dict) and r.get("id") == "p4-precision-drop"]
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    plan = ns.plan_next(card)
    blob = json.dumps(plan, ensure_ascii=False)
    assert plan.get("task_type") != "implement" or \
        (plan.get("detail") or {}).get("tag") != "p4-precision-drop", blob[:500]
    reason = str(plan.get("reason") or "")
    assert "候选池耗尽" in reason, "队列被 refuted 清空时必须说清「候选池耗尽」：%r" % reason
    assert "op-constrain" in reason or "新登记" in reason, reason
    assert "p4-precision-drop" not in reason.split("候选池耗尽")[0], reason


def test_proposed_is_not_an_implement_action(tmp_path, ns):
    """`status=proposed`（拟做）不是待做 —— 不许派成 implement。"""
    card = _copy_card(tmp_path)
    doc = _moe_doc()
    doc["candidates"] = [
        {"id": "auto-x", "status": "proposed", "direction": "precision-drop",
         "priority": 1, "expect": "0%", "change_scope": "fixture"}]
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    assert not (plan.get("task_type") == "implement"
                and det.get("tag") == "auto-x"), plan


# ===================================================== 3. rule_id 拆分
@pytest.fixture(scope="module")
def checks():
    return _load("_fix18_opgate_checks", SCRIPTS / "opgate_checks.py")


def _hook_card(tmp_path, force="hip", champion="impl-kpack"):
    card = tmp_path / "op-x"
    card.mkdir(parents=True)
    (card / "candidates.yaml").write_text(
        "defaults:\n  base: %s\n  %s\n"
        "directions:\n- id: d1\n  status: open\n  refutes: 0\n"
        "candidates:\n- id: impl-a\n  direction: d1\n  status: pending\n"
        "- id: impl-b\n  direction: d1\n  status: pending\n  language: hip\n"
        % (champion, ("  force_language: %s" % force) if force else ""),
        encoding="utf-8")
    (card / "baselines").mkdir()
    (card / "baselines" / "base.json").write_text(
        json.dumps({"base": champion}), encoding="utf-8")
    return card


def _rt(checks, card, tag):
    return checks.run_target_problems(
        "python3 -I Plugins/ops/engine/loop.py -C %s run %s" % (card, tag), str(card))


def test_language_gate_has_gate_language_rule_id(checks, tmp_path):
    card = _hook_card(tmp_path)
    probs = _rt(checks, card, "impl-a")           # Triton 候选 + force_language=hip
    assert probs, probs
    rids = [p[0] for p in probs]
    assert "gate.language" in rids, rids
    lang = [p for p in probs if p[0] == "gate.language"][0]
    assert "语言门" in lang[1]


def test_champion_remeasure_has_its_own_rule_id(checks, tmp_path):
    card = _hook_card(tmp_path, force=None, champion="impl-b")
    probs = _rt(checks, card, "impl-b")           # 重测冠军（impl-b 声明了 hip）
    assert probs, probs
    rids = [p[0] for p in probs]
    assert "gate.run_target.champion_remeasure" in rids, rids
    msg = [p for p in probs if p[0] == "gate.run_target.champion_remeasure"][0][1]
    assert "重测" in msg and "champion" in msg
    assert "gate.language" not in rids, "重测冠军不是语言门，不许混用 rule_id：%r" % rids


def test_both_rule_ids_can_appear_together(checks, tmp_path):
    """同一个 tag 同时撞语言门 + 冠军重测时，两条各自带自己的 rule_id。"""
    card = _hook_card(tmp_path, force="hip", champion="impl-a")
    probs = _rt(checks, card, "impl-a")
    rids = {p[0] for p in probs}
    assert {"gate.language", "gate.run_target.champion_remeasure"} <= rids, rids


def test_each_rule_id_has_own_how_to_satisfy(checks):
    """两个 rule_id 各自在 `plan/blocked.py::RULES` 里带 how_to_satisfy。"""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location(
        "_fix18_blocked", str(ENGINE / "plan" / "blocked.py"))
    m = _ilu.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    for rid in ("gate.language", "gate.run_target.champion_remeasure"):
        spec_ = m.RULES.get(rid) or {}
        assert spec_, "RULES 里缺 %s" % rid
        assert spec_.get("how_to_satisfy"), "%s 缺 how_to_satisfy" % rid
        assert spec_.get("threshold"), "%s 缺 threshold" % rid
    # 两条的满足方式必须**不同**（同一条文案就等于没拆）
    assert (m.RULES["gate.language"]["how_to_satisfy"]
            != m.RULES["gate.run_target.champion_remeasure"]["how_to_satisfy"])


def test_hook_passes_rule_ids_through(checks):
    """hook 侧：元组 rule_id 原样透传（不再被压成 `gate.run_target`）。"""
    hook = _load("_fix18_ops_gate", HOOKS / "ops_gate.py")
    assert hook._hook_rule_id("gate.language") == "gate.language"
    assert hook._hook_rule_id("gate.run_target.champion_remeasure") == \
        "gate.run_target.champion_remeasure"
    # 老的分类码仍然映射
    assert hook._hook_rule_id("N") == "gate.run_target"
    assert hook._hook_rule_id("G") == "gate.measure_bypass"
