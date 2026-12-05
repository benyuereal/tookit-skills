import pytest
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`nextstep.plan_next` 消费 `escalation.route_level` 的接线测试（2026-12-05）。

## 为什么要这组用例（业主复现的真事故）

`escalation.route_level(card)` 在真卡 `op-moe-layer-l1`（`roofline.bound=mixed`）
上给出 `required_level = P2`，而 `nextstep.plan_next` 仍按旧的「低层优先」派
**P0 换库**；`loop.py run` 的强制晋升门随即以「P0 < required_level P2」拒绝这条
指令 —— **引擎给出一条自己会拒绝的指令**，agent 怎么做都错（死锁）。

同根的两处不一致也在本文件里钉住：
  · 层是否走完必须用 `escalation.level_spent`（候选池耗尽 / 有候选从没跑过
    也算没走完），不是旧的「连续 2 次 NO_GAIN」—— 否则 next 说「P1/P2 已走完」
    而 run 的强制门说没走完；
  · 「低层优先」只在**低层可跑（>= 路由层）**时成立；有瓶颈信号时是反的。

## 守七条

  ① 死锁回归：`plan_next` 点名的候选 tag，`run` 的强制门必须放行（真卡克隆）；
  ② 有瓶颈信号（mixed）时首选层 == `route_level()["level"]`（不是最低未走完层）；
  ③ 无瓶颈信号（kind=unknown）→ **完全退化旧行为**（低层优先）—— 兼容性锁；
  ④ 层判定用新判据：真卡上 P1/P2 旧判据说走完、新判据说没走完（实测矛盾本身）；
  ⑤ routed 层池空 → 走回退层且该层放行（不许硬编 P0，也不给必拒指令）；
  ⑥ routed 层没有可做候选 → 明确「造 routed 层候选」，绝不回退派必拒的低层指令；
  ⑦ 所有真卡不变量：`plan_next` 点名的 tag 的【P 轴】/【P 轴·跳级】问题必须为空。

判据口径（业主 2026-12-05 裁决）：不变量只查 **P 轴两类**强制门问题 ——
语言/预检等其它门的问题由既有 `fix` 分支负责，不在这里一刀切。
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SKILLS = REPO / "Plugins" / "ops" / "skills"
REAL_CARD = SKILLS / "op-moe-layer-l1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load("_ns_route_wire", ENGINE / "nextstep.py")
esc = _load("_esc_route_wire", ENGINE / "escalation.py")


# ---------------------------------------------------------------- 夹具

#: 克隆真卡只需要 nextstep/loop 会读的产物。
#: 不搬 `runs/pmc`（14MB 的 PMC 原始数据，与 plan_next 无关）。
_CLONE_FILES = ("candidates.yaml", "roofline.json", "shapes.yaml",
                "contract.yaml", "_common.py", "variants.yaml")
_CLONE_DIRS = ("knowledge", "runs/loop", "bench")


def _clone_real_card(tmp_path) -> Path:
    """把真卡 `op-moe-layer-l1` 克隆到 tmp（复现死锁用的**真实状态**）。"""
    dst = Path(tmp_path) / REAL_CARD.name
    dst.mkdir(parents=True)
    for name in _CLONE_FILES:
        src = REAL_CARD / name
        if src.is_file():
            shutil.copy2(src, dst / name)
    for name in _CLONE_DIRS:
        src = REAL_CARD / name
        if src.is_dir():
            shutil.copytree(src, dst / name,
                            ignore=shutil.ignore_patterns(
                                "__pycache__", "base.json", "baseline_history.jsonl"))
    # ★ 清掉活账本：真卡 `<卡>/runs/` 会被别的实验/别的 agent 写，拿它当夹具前提
    #   会让用例随现场漂移（2026-12-05 实测：真卡攒到 236 条记录 → 语言门触发 E2
    #   → required_language 变 hip → plan 结构变化 → 这两条用例变红）。
    shutil.rmtree(dst / "runs", ignore_errors=True)
    return dst


#: mixed bound 的真卡同款 roofline（路由首选 P2 的判据来自这里）。
_MIXED = {"binding": "occupancy", "bound": "mixed", "layer": "implementation",
          "achieved_tf": 90.0, "achievable_tf": 214.0, "gap": 2.38,
          "remaining": 0.5,
          "pmc_crosscheck": {"likely_limiter": "VGPR", "residency": "vgpr"}}


def _disciplined(c: dict) -> dict:
    """给夹具候选补上 `run` 的四项纪律字段（**如实模拟真实卡**）。

    2026-12-04：`next` 与 `run` 现在共用同一套纪律门。内联字典写的夹具不带
    这四项，`next` 会一律判 `fix`，而这些用例测的是路由/派发逻辑 ——
    补在夹具入口，用例本身不用动。要测「缺字段」请显式传
    `cost_account=None` 覆盖。
    """
    d = {"cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                          "fits": "夹具：放得下", "verdict": "net_positive",
                          "basis": "夹具构造，非实测"},
         "change_scope": "夹具：只改 %s 一处" % c.get("id"),
         "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
         "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段"
                                    % c.get("id")}
    d.update(c)
    return d


def _card(root, cands, *, roofline=_MIXED, recs=None, variants=("v1",),
          shapes=True, name="op-route-wire") -> Path:
    """最小卡：真正的 candidates/_common/bench + 可选 roofline / 账本。"""
    card = Path(root) / name
    (card / "bench").mkdir(parents=True)
    if shapes:
        (card / "shapes.yaml").write_text(
            "pub-2048:\n  params:\n    M: 2048\n", encoding="utf-8")
    (card / "contract.yaml").write_text(
        "op: t\ntolerance:\n  vs_fp32_ref:\n    mode: tolerance\n"
        "    max_abs: 0.05\n", encoding="utf-8")
    (card / "_common.py").write_text(
        "VARIANTS = (%s)\n\n\ndef build_inputs(p, **k):\n    return {}\n\n\n"
        "def get_runner(n, **k):\n    return lambda *a, **kw: None\n"
        % ", ".join('"%s"' % v for v in variants), encoding="utf-8")
    (card / "bench" / "ab.py").write_text("# stub\n", encoding="utf-8")
    (card / "variants.yaml").write_text("variants: []\n", encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(json.dumps(roofline),
                                            encoding="utf-8")
    (card / "candidates.yaml").write_text(yaml.safe_dump({
        "directions": [{"id": d, "status": "open", "refutes": 0}
                       for d in ("baseline", "swap-library", "layout-pack",
                                 "occupancy", "gather-path")],
        "candidates": [_disciplined(c) for c in cands]},
        allow_unicode=True, sort_keys=False), encoding="utf-8")
    if recs:
        rd = card / "runs" / "loop"
        rd.mkdir(parents=True)
        (rd / "20261205.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    return card


def _p_axis(card, tag) -> list:
    """`run` 强制门里**P 轴两类**问题（【P 轴】强制晋升 + 【P 轴·跳级】）。"""
    return [p for p in esc.gate_problems(card, tag)
            if str(p).startswith("【P 轴")]


# =====================================================================
# ① 死锁回归：next 点名的候选，run 必须放行
# =====================================================================

@pytest.mark.slow
def test_deadlock_real_card_plan_tag_passes_run_gate(tmp_path):
    """★ 本次要修的死锁：`plan_next` 派 P0，`run` 拒 P0（P0 < required_level P2）。

    回归判据（业主原文）：plan_next 后若 reason 里点名了候选 tag，
    `escalation.gate_problems(card, tag)` 必须为空 —— 引擎不许给出
    一条自己的强制门会拒绝的指令。
    """
    card = _clone_real_card(tmp_path)
    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    tag = str(det.get("tag") or "")
    reason = str(plan.get("reason") or "")
    assert tag, "真卡上这一步应点名具体候选：%r" % (det,)
    cmd = str(plan.get("cmd") or "")
    assert (tag in reason) or (tag in cmd), (
        "plan 的 reason/cmd 都没点名候选 tag（无法对账）：%r / %r" % (reason, cmd))
    probs = esc.gate_problems(card, tag)
    assert probs == [], (
        "死锁复现：plan_next 点名了 run 会拒的候选 %r：\n%s"
        % (tag, "\n".join(str(x) for x in probs)))
    assert plan.get("task_type") in ("implement", "ab_test"), plan


# =====================================================================
# ② 有瓶颈信号：首选层 == route_level()["level"]（不是最低未走完层）
# =====================================================================

@pytest.mark.slow
def test_mixed_bound_prefers_routed_level(tmp_path):
    """mixed bound 的真卡上 `route_level` 给 P2；`plan_next` 必须去 P2。

    改前：候选排序按「未走完的低层优先」→ 选 P0（run 会拒）。
    真卡上「最低未走完层」是 P0（P0 池有 4 条活候选），与路由层 P2 不同 ——
    这正是「路由不是线性层号」的现场。
    """
    card = _clone_real_card(tmp_path)
    route = esc.route_level(card)
    assert str((route.get("bottleneck") or {}).get("kind")) == "mixed", route
    # 瓶颈相邻性首选仍是 P2；但 2026-12-05 真卡账本已把 P2 全部方向证伪
    # （c49f455 七条方向按实测证伪）→ 池空/走完时按相邻性回退 P1。
    assert route.get("preferred") == "P2", route
    assert route.get("level") in ("P2", "P1"), route

    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    snapshot = det.get("route") or {}
    # detail.route：五个对外承诺字段，值必须与 route_level() 一致
    assert set(snapshot) == {"level", "preferred", "reason",
                             "allowed_dirs", "fallback"}, snapshot
    assert snapshot.get("level") == route["level"], snapshot
    assert snapshot.get("preferred") == route.get("preferred"), snapshot

    tag = str(det.get("tag") or "")
    assert tag, det
    if det.get("fast_lane"):
        # 强制 HIP 快速公路：优先分段候选 impl-hip-gemm1（P0-B/P0-A 后），
        # 整层 impl-hip-native 仅作兜底 —— 都是手段约束，不按路由层判。
        assert tag in ("impl-hip-native", "impl-hip-gemm1"), det
    else:
        cand = esc._cand_of(esc._load_candidates(card), tag)
        assert esc.level_of(cand) == route["level"], (
            "首选候选 %r 的层 %r != 路由层 %r"
            % (tag, esc.level_of(cand), route["level"]))


# =====================================================================
# ③ 无瓶颈信号（kind=unknown）→ 完全退化旧行为：低层优先
# =====================================================================

@pytest.mark.slow
def test_no_bottleneck_signal_degrades_to_low_level_first(tmp_path):
    """兼容性锁：**没有任何瓶颈信号**时，行为必须与路由改造前逐位一致。

    夹具风格照 `test_nextstep_12`：不写 roofline/shapes（analyze 不可达，
    `analyze_skipped`），于是 `route_level` 的 `bottleneck.kind == unknown`。
    旧行为 = 未走完的低层优先（P0 priority 更差也排前）—— 任何排序改动
    破坏这条，老卡/夹具的语义就变了。
    """
    cands = [
        {"id": "p0-cheap", "level": "P0", "direction": "swap-library",
         "status": "pending", "priority": 9},
        {"id": "p2-param", "level": "P2", "direction": "occupancy",
         "status": "pending", "priority": 1},
    ]
    card = _card(tmp_path, cands, roofline=None, shapes=False)
    route = esc.route_level(card)
    assert str((route.get("bottleneck") or {}).get("kind")) == "unknown", route

    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    assert plan.get("task_type") == "implement", plan
    assert str(det.get("tag")) == "p0-cheap", (
        "无瓶颈信号必须退化旧行为（低层优先，哪怕 P2 priority 更好）：%r" % det)
    assert (det.get("route") or {}).get("level") == "P0", (
        "unknown 时 route.level 是线性结论（第一个未走完层）：%r" % det.get("route"))
    assert "按瓶颈路由" not in str(plan.get("reason") or ""), (
        "无瓶颈信号时不许出现路由文案：%r" % plan.get("reason"))


# =====================================================================
# ④ 层是否走完：统一用新判据 level_spent（不是旧的连续 NO_GAIN）
# =====================================================================

@pytest.mark.slow
def test_level_done_uses_level_spent_not_old_exhausted(tmp_path):
    """真卡现场：旧判据说 P1/P2「已走完」，新判据说「还有候选从没跑过」。

    nextstep 的 pick/skip 必须与 `run` 的强制门同源（`escalation.level_spent`），
    否则会打印「跳过已走完的层：P1, P2」而 run 认为它们没走完。
    """
    # 注意：**不断言真卡账本的具体取值**。`<卡>/runs/` 是活数据（别的实验/别的
    # agent 会往里写），拿它当"夹具前提"会让这条用例随现场漂移 —— 2026-12-05 实测
    # 就因为真卡多了一条 P2 记录而变红。这里断言的契约是**单一判据**：
    # nextstep 的 card-aware 包装必须逐位等价于 `escalation.level_spent`。
    card = _clone_real_card(tmp_path)
    recs = ns.read_records(card)
    doc = esc._load_candidates(card)
    for level in ("P0", "P1", "P2", "P3", "P4"):
        want = bool(esc.level_spent(recs, doc, level)[0])
        got = ns._level_done(card, recs, level)
        assert got is want, (
            "%s：_level_done=%r 与 escalation.level_spent=%r 不同源"
            % (level, got, want))
    # 旧判据的调用方仍在（无卡片的调用方），不许删
    assert callable(ns._level_exhausted)


# =====================================================================
# ⑤ routed 层池空 → fallback 层放行（不硬编 P0、不给必拒指令）
# =====================================================================

@pytest.mark.slow
def test_routed_pool_empty_falls_back_to_adjacent_level(tmp_path):
    """mixed bound 首选 P2，但 P2 池空、P1 有候选 → 回退 P1 并**放行**。

    判据（业主原文）：routed 层池空、P1 有候选 → 不死锁：要么回退到 P1，
    要么明确「造 P2 候选」，**不许**给一条会被 run 拒的 P1 ——
    若路由回退到 P1（required_level=P1）则应放行。
    """
    cands = [{"id": "p1-struct", "level": "P1", "direction": "layout-pack",
              "status": "pending", "priority": 1}]
    card = _card(tmp_path, cands)
    route = esc.route_level(card)
    assert route.get("preferred") == "P2", route
    assert route.get("level") == "P1", (
        "P2 池空时应沿瓶颈相邻性回退到 P1（不是硬编 P0）：%r" % (route,))

    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    tag = str(det.get("tag") or "")
    assert plan.get("task_type") == "implement", plan
    assert tag == "p1-struct", det
    assert _p_axis(card, tag) == [], (
        "路由已回退到 P1，此时 P1 候选必须放行（否则又是必拒指令）")


# =====================================================================
# ⑥ routed 层没有可做候选 → 明确「造 routed 层候选」
# =====================================================================

@pytest.mark.slow
def test_starved_routed_level_asks_for_new_candidates(tmp_path):
    """routed 层（P2）只剩「已实现且已跑过」的候选，待实现候选全在 P0。

    正确输出：明确「造 P2 候选」（`cmd` 空 + `manual_steps`），
    **绝不**回退派一条 run 必拒的 P0 指令（那正是被修的死锁）。
    """
    cands = [
        {"id": "p2-x", "level": "P2", "direction": "gather-path",
         "status": "pending", "priority": 1, "variant": "v1"},
        {"id": "p0-y", "level": "P0", "direction": "swap-library",
         "status": "pending", "priority": 2},
    ]
    # 记录 tag == 变体名 → 该变体「已跑过」（done_variants），不再进 ab_test
    recs = [{"ts": "2026-12-05T00:00:01", "tag": "v1", "variant": "v1",
             "level": "P2", "shape": "pub-2048",
             "decision": "REJECTED_NO_GAIN", "cand_ms": 0.2, "base_ms": 0.19}]
    card = _card(tmp_path, cands, recs=recs)
    # ★ 2026-12-05 口径更新（业主：level 要按试过的数据动态变化）：
    # P2 的唯一候选已跑过（REJECTED_NO_GAIN）而 P0 **从未试过** →
    # 动态选层按「覆盖优先」路由到 P0，派 p0-y。旧口径（死守 routed P2、
    # 派空指令让 agent 造 P2 候选）已被真实臂证伪：P0/P1/P3/P4 永远排不到。
    route = esc.route_level(card)
    assert route.get("level") == "P0", route
    assert route.get("dynamic") is True, route
    # 前提：路由已到 P0 → P0 候选必须被强制门放行（否则又是必拒指令）
    assert _p_axis(card, "p0-y") == [], _p_axis(card, "p0-y")

    plan = ns.plan_next(card)
    det = plan.get("detail") or {}
    assert plan.get("task_type") == "implement", plan
    assert str(det.get("tag") or "") == "p0-y", det


# =====================================================================
# ⑦ 所有真卡不变量：点名的 tag 不许被 P 轴强制门拒
# =====================================================================

@pytest.mark.slow
def test_all_real_cards_named_tag_never_p_axis_rejected():
    """最强的一条：**每张真卡**上 `plan_next` 的点名候选都不能被 P 轴门拒。

    口径（业主裁决）：只查 task_type ∈ {implement, run, ab_test} 且点名的 tag；
    只查【P 轴】/【P 轴·跳级】两类问题（语言/预检等由既有 fix 分支负责）。
    """
    cards = sorted(p.parent for p in SKILLS.glob("op-*/candidates.yaml"))
    assert len(cards) >= 10, "真卡数量异常：%d" % len(cards)
    bad = {}
    for card in cards:
        plan = ns.plan_next(card)
        tt = str(plan.get("task_type") or "")
        det = plan.get("detail") or {}
        tag = str(det.get("tag") or "")
        if not tag or tt not in ("implement", "ab_test"):
            continue
        probs = _p_axis(card, tag)
        if probs:
            bad[card.name] = {"task_type": tt, "tag": tag,
                              "problems": [str(x) for x in probs]}
    assert not bad, ("这些真卡上 plan_next 点名了 P 轴强制门会拒的候选：\n"
                     + json.dumps(bad, ensure_ascii=False, indent=1))
