#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`run` 的两个死点守卫：冠军可测 / 不许自己跟自己比。

## 为什么（真臂 attempt-13 实测，2026-12-05）

1) **冠军不可测**：`_common.py::VARIANTS` 里有 `impl-hip`、baselines/variants 齐全、
   交付物也是它，但 `candidates.yaml` 里**没有**这个条目 →
   `run impl-hip` 被拒：「不在 candidates.yaml 的队列里」→ agent 现场补
   direction/expect/action_class 才能测（约 2 分钟）。这是 D25 的第二半。
2) **自己跟自己比**：base 已提升为 `impl-hip`，agent 又跑 `run impl-hip` →
   判 INCONCLUSIVE（−0.24% 在噪声内）→ 不能 claim/交付，白烧一轮。

| # | 判据 |
|---|---|
| ① | 已知变体（VARIANTS）缺队列条目 → 自动合成 **calibration** 候选（不吃方向预算） |
| ② | 未注册的未知 tag 仍按原判据拒跑（不能拿"已知变体"当万能通行证） |
| ③ | 候选 == 当前 base 且没显式 `--base-impl` → 拒跑并给可执行出路 |
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/loop.py"


def _load_loop():
    spec = importlib.util.spec_from_file_location("_loop_champ_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


loop = _load_loop()


def _card(tmp_path, variants=("impl-x", "impl-y"), dirs=("baseline", "occupancy")):
    card = tmp_path / "op-test-card"
    card.mkdir(parents=True)
    (card / "_common.py").write_text(
        'VARIANTS = (%s)\n' % ", ".join('"%s"' % v for v in variants),
        encoding="utf-8")
    (card / "candidates.yaml").write_text(
        "bottleneck:\n  bound: mixed\n"
        "directions:\n" + "".join(
            "  - {id: %s, statement: x, status: open, refutes: 0}\n" % d
            for d in dirs)
        + "candidates: []\nrefuted: []\n", encoding="utf-8")
    return card


def _cands():
    return {"bottleneck": {"bound": "mixed"},
            "directions": [{"id": "baseline", "status": "open", "refutes": 0},
                           {"id": "occupancy", "status": "open", "refutes": 0}],
            "candidates": [], "refuted": []}


# ── ① 已知变体自动登记为 calibration ─────────────────────────────────
def test_known_variant_tags_from_common(tmp_path):
    card = _card(tmp_path)
    assert loop._known_variant_tags(card) == {"impl-x", "impl-y"}


def test_synth_candidate_is_calibration_and_compliant(tmp_path):
    card = _card(tmp_path)
    cands = _cands()
    c = loop._synth_calibration_candidate(card, cands, "impl-x")
    assert c["id"] == "impl-x"
    assert c["purpose"] == "calibration", "不能声称优化收益"
    assert c["counts_as_optimization"] is False
    assert c["direction"] in {"baseline", "occupancy"}
    assert c["action_class"] in loop.BOUND_ACTIONS["mixed"]
    # 归因门：direction=baseline 不在 surfaces.yaml → 必须自带该 bound 允许的 class
    _classes = set((loop._bound_map().get("mixed") or {}).get("classes") or [])
    assert c.get("class"), "calibration 候选缺 class（会被归因门拒）"
    if _classes:
        assert c["class"] in _classes, (c["class"], sorted(_classes))
    assert c["source"] == "engine:known-variant-certify"
    # 四项纪律字段必须齐（否则 run 的纪律门会拒）
    for k in ("cost_account", "change_scope", "expected_evidence",
              "precise_target_evidence"):
        assert c.get(k), "缺 %s" % k
    assert c["cost_account"]["verdict"] == "neutral"


def test_autosynth_adds_only_known_and_is_idempotent(tmp_path):
    card = _card(tmp_path)
    cands = _cands()
    declared = {}
    got = loop._autosynth_known_variants(card, cands, declared,
                                         ["impl-x", "no-such-tag"])
    assert got == ["impl-x"]
    assert "impl-x" in declared
    assert any(c.get("id") == "impl-x" for c in cands["candidates"])
    # 幂等
    assert loop._autosynth_known_variants(card, cands, declared, ["impl-x"]) == []


# ── ② 未知 tag 仍拒（不放松原判据）────────────────────────────────
def test_unknown_tag_not_synthesized(tmp_path):
    card = _card(tmp_path)
    cands = _cands()
    declared = {}
    assert loop._autosynth_known_variants(card, cands, declared,
                                          ["impl-zzz"]) == []
    assert declared == {}


# ── ③ 自己跟自己比 ───────────────────────────────────────────────
def _case_test_self_compare_is_rejected_with_actionable_hint():
    msg = loop._self_compare_problem(["impl-hip"], "impl-hip")
    assert msg, "必须拦"
    assert "自己跟自己" in msg
    assert "--base-impl" in msg, "要给出可执行出路"


def _case_test_self_compare_allowed_when_explicit_base():
    assert loop._self_compare_problem(["impl-hip"], "impl-hip",
                                      explicit_base="impl-a") == ""


def _case_test_different_candidate_is_fine():
    assert loop._self_compare_problem(["impl-a"], "impl-hip") == ""


def test_synth_candidate_passes_surface_attribution(tmp_path):
    """合成候选必须真过归因门（不是"看起来有 class"）。

    真臂 attempt-16 实测：run impl-hip 被拒
    「direction=baseline 不在 surfaces.yaml 里，且没写 parent_surface 或 class」。
    """
    card = _card(tmp_path)
    (card / "roofline.json").write_text(
        '{"bound": "mixed", "achievable_tf": 200, "achieved_tf": 90}',
        encoding="utf-8")
    cands = _cands()
    cands["bottleneck"] = {"bound": "mixed",
                           "derive_evidence": "roofline.json 实测"}
    declared = {}
    loop._autosynth_known_variants(card, cands, declared, ["impl-x"])
    probs = loop.bottleneck_problems(cands, tags={"impl-x"}, card=card)
    assert probs == [], probs


def test_backfill_class_for_existing_calibration_candidate(tmp_path):
    """老卡上已存在的 calibration 候选缺 class → run 时回填（归因门需要）。

    真臂 attempt-16 实测：persist 早期版本写进卡的条目没 class，
    `run impl-hip` 被归因门拒（手补才跑通）。这里守运行时兜底。
    """
    card = _card(tmp_path)
    cands = _cands()
    cands["bottleneck"] = {"bound": "mixed"}
    existing = {"id": "impl-hip", "purpose": "calibration",
                "direction": "baseline"}
    cands["candidates"].append(existing)
    declared = {"impl-hip": existing}
    fixed = loop._backfill_calibration_classes(cands, declared, ["impl-hip"])
    assert fixed == ["impl-hip"]
    cls = existing.get("class")
    assert cls in set((loop._bound_map().get("mixed") or {}).get("classes") or [])
    # 幂等
    assert loop._backfill_calibration_classes(cands, declared, ["impl-hip"]) == []


def test_backfill_skips_non_calibration(tmp_path):
    card = _card(tmp_path)
    cands = _cands()
    cands["bottleneck"] = {"bound": "mixed"}
    c = {"id": "impl-opt", "purpose": "performance", "direction": "baseline"}
    cands["candidates"].append(c)
    declared = {"impl-opt": c}
    assert loop._backfill_calibration_classes(cands, declared, ["impl-opt"]) == []
    assert "class" not in c


def test_module_cases():
    run_function_cases([
        ("test_self_compare_is_rejected_with_actionable_hint", _case_test_self_compare_is_rejected_with_actionable_hint),
        ("test_self_compare_allowed_when_explicit_base", _case_test_self_compare_allowed_when_explicit_base),
        ("test_different_candidate_is_fine", _case_test_different_candidate_is_fine),
    ])
