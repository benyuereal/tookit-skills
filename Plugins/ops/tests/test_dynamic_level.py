#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P 层**动态选层**（按试过的方向 + 采集的数据），不是静态 bottleneck 映射。

## 为什么（2026-12-05 真臂 + 归因实测）

`moe-layer-l1-opt` 上：P2 的两个方向（occupancy/grid-tail）被证伪 **9 次**，
但候选池里还有 6 个 P2 方向没试、P0/P1/P3/P4 的 **14 条候选一条没跑过**；
路由却一直停在 P2（因为 `auto-*` 变体名的记录 `level=unknown`，按层统计恒 0）。
后果：agent 反复重试同一方向，永远到不了 P0–P4。

本文件守四条：
| # | 判据 |
|---|---|
| ① | 没有账本数据 → 保持 bottleneck 首选层（不跳级） |
| ② | 已有数据 + 存在从未试过的层 → 选**层号最低**的未试层（P0 先） |
| ③ | 层数据全来自「auto-* 变体名 + level=unknown」也能正确归属 |
| ④ | P0 换库阶段**不受语言轴约束**（换实现栈 ≠ 写 kernel） |
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


esc = _load("_esc_dyn_test", ENGINE / "escalation.py")

ROOF_MIXED = {"schema": 1, "bound": "mixed", "binding": "occupancy",
              "achieved_tf": 89.67, "achievable_tf": 213.9,
              "measured_us": 95.8, "ceiling": {"max_tf_at_current_grid": 90.0}}


def _cand(cid, level, direction, **kw):
    c = {"id": cid, "level": level, "direction": direction,
         "status": "pending", "language": "triton"}
    c.update(kw)
    return c


def _card(tmp_path, cands, recs=None):
    card = tmp_path / "op-moe-layer-l1"
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(yaml.safe_dump({
        "directions": [{"id": d, "status": "open", "refutes": 0}
                       for d in sorted({c["direction"] for c in cands})],
        "bottleneck": {"bound": "mixed", "derive_evidence": "roofline.json 实测"},
        "candidates": cands, "refuted": []}, allow_unicode=True),
        encoding="utf-8")
    (card / "roofline.json").write_text(json.dumps(ROOF_MIXED), encoding="utf-8")
    if recs:
        rd = card / "runs" / "loop"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "20261205.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8")
    return card


def _rec(tag, decision, cand_id=None, level="unknown", direction="occupancy"):
    return {"ts": "2026-12-05T01:00:00", "tag": tag,
            "candidate": cand_id or tag, "level": level,
            "direction": direction, "decision": decision, "delta_pct": 5.0}


CANDS = [
    _cand("p0-swap-aiter-ck-moe", "P0", "swap-library",
          library="aiter", coverage={"binding_hit": True}),
    _cand("p1-layout-pack", "P1", "layout-pack"),
    _cand("p2-occupancy", "P2", "occupancy"),
]


# ── ① 没有数据 → 保持 bottleneck 首选（mixed → P2），不跳级 ──────────
def test_no_records_keeps_bottleneck_preferred(tmp_path):
    card = _card(tmp_path, CANDS)
    r = esc.route_level(card)
    assert r["level"] == "P2", r       # 首轮保持 bottleneck 首选
    assert "首选 P2" in r["reason"] or "P2 尚未试过" in r["reason"], r["reason"]


# ── ② P2 已试且无采纳 → 选最低未试层 P0 ────────────────────────────
def test_p2_failed_but_untried_levels_route_to_p0(tmp_path):
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy"),
            _rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy")]
    card = _card(tmp_path, CANDS, recs)
    r = esc.route_level(card)
    assert r["level"] == "P0", r
    assert r.get("dynamic") is True
    assert "覆盖" in r["reason"]


# ── ③ 记录 level=unknown 也能按 candidate id 归属层 ────────────────
def test_stats_attributions_auto_variant_to_candidate_level(tmp_path):
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy")]
    card = _card(tmp_path, CANDS, recs)
    st = esc.level_stats(esc._load_candidates(card), esc._load_records(card))
    assert st["P2"]["attempts"] >= 1
    assert st["P2"]["nogain"] >= 1
    assert st["P0"]["attempts"] == 0


# ── ④ P0 试完（失败）→ 下一个未试层 P1 ─────────────────────────────
def test_after_p0_also_fails_route_to_p1(tmp_path):
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy"),
            _rec("auto-p0-swap-aiter-ck-moe", "REJECTED_NO_GAIN",
                 "p0-swap-aiter-ck-moe", direction="swap-library")]
    card = _card(tmp_path, CANDS, recs)
    r = esc.route_level(card)
    assert r["level"] == "P1", r


# ── ⑤ P0 换库阶段不受语言轴约束 ──────────────────────────────────
def test_p0_swap_library_needs_no_language_switch(tmp_path):
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy")]
    card = _card(tmp_path, CANDS, recs)
    lang, why = esc.required_language(card, "P0")
    assert lang == "triton", (lang, why)
    assert "P0 换库" in why


# ── ⑥ 门：P0 候选放行、P2 候选被跳级门拒 ─────────────────────────
def test_gate_allows_p0_blocks_p2_jump(tmp_path):
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy")]
    card = _card(tmp_path, CANDS, recs)
    p0 = esc.gate_problems(card, "p0-swap-aiter-ck-moe")
    assert p0 == [], p0
    p2 = esc.gate_problems(card, "p2-occupancy")
    assert any("跳级" in x or "最低未走完层" in x for x in p2), p2


# ── ⑦ 已注册变体的复测不受语言轴约束 ─────────────────────────────
def test_only_champion_or_calibration_exempt_from_language_axis(tmp_path):
    """强制 HIP（2026-12-05 业主指示）：语言轴只豁免「冠军复测 / calibration」。

    旧实现「变体注册过就豁免」→ agent 可新写 Triton 变体、注册进 VARIANTS 绕过强制 hip。
    新判据：新 Triton 变体一律拒；冠军（baselines/base.json::base）与
    purpose=calibration 仍可复测。
    """
    recs = [_rec("auto-p2-occupancy", "REJECTED_NO_GAIN", "p2-occupancy")]
    card = _card(tmp_path, CANDS, recs)
    (card / "_common.py").write_text(
        'VARIANTS = ("impl-kpack", "impl-new-triton")\n', encoding="utf-8")
    doc = yaml.safe_load((card / "candidates.yaml").read_text())
    doc["candidates"] += [
        {"id": "impl-kpack", "level": "P1", "direction": "layout-pack",
         "status": "pending", "variant": "impl-kpack", "language": "triton"},
        {"id": "impl-new-triton", "level": "P1", "direction": "layout-pack",
         "status": "pending", "variant": "impl-new-triton", "language": "triton"},
    ]
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    # 冠军 = impl-kpack → 复测豁免
    (card / "baselines").mkdir(exist_ok=True)
    (card / "baselines" / "base.json").write_text(
        '{"base": "impl-kpack", "ms": 0.1574}', encoding="utf-8")
    # 把 required_language 钉成 hip（本用例只验语言门，不构造 E 条件）
    _orig = esc.required_language
    esc.required_language = lambda *a, **k: ("hip", "测试：强制 hip")
    try:
        probs_champ = esc.gate_problems(card, "impl-kpack")
        assert [x for x in probs_champ if "语言轴" in str(x)] == [], probs_champ
        # 新 Triton 变体（注册了但非冠军）→ 必须被语言轴拒
        probs_new = esc.gate_problems(card, "impl-new-triton")
        assert any("语言轴" in str(x) for x in probs_new), probs_new
    finally:
        esc.required_language = _orig
