#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-A：roofline / denominator 口径一致性断言（ADR-001，2026-12-06）。

## 为什么（这个测试守的是一次真实漂移）

同一张 `op-moe-layer-l1` 的 `achieved_tf` 在一天里出现过三个值：
**89.67 → 102.49 → 54.73**（util 41.9% → 47.9% → 25.6%）。根因有两个：

1. **多源**：`brief` / `status` / `roofline` 消费方各读一个字段、各算一遍；
2. **分子分母不同范围**：模型 FLOPs 是「gemm1 段」，而 `sync_achieved_from_ledger`
   拿账本「整层耗时」当分母 —— 54.73 既不是段 TF 也不是整层 TF。

修法：`Plugins/ops/engine/perf_targets.py::roofline_view(card)` 成为唯一入口，
分母按 `DENOMINATOR_POLICY` 取（`roofline_inputs.same_shape_measured` >
`achievable_tf_dense_reference` > 旧 schema `achievable_tf` > `pure_compute` >
`unknown`），并把一致性断言机器化。本文件**锁住**这些判据：

| # | 判据 |
|---|---|
| ① | 分母优先级逐档生效；缺就 `unknown`，不许回落标称峰值/历史值 |
| ② | `achieved ≤ ceiling.max_tf ≤ achievable`、`0 ≤ util ≤ 1`、`binding ∈ 合法枚举`、分母可追溯 |
| ③ | 现有卡跑通：moe 得到 89.67 TF / 213.9 TF / 41.9% / gap 2.39，且**不采用** 54.73 |
| ④ | 数据不一致 → `unknown`（不 fallback 到不一致值）；存量字段漂移要被点名 |
| ⑤ | brief 的「可及率/差距」由同一函数生成（不再自己除） |
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PT_PATH = REPO / "Plugins/ops/engine/perf_targets.py"
BRIEF_PATH = REPO / "scripts/brief.py"
SKILLS = REPO / "Plugins/ops/skills"
MOE = SKILLS / "op-moe-layer-l1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


PT = _load("_pt_roofline_consistency", PT_PATH)
BRIEF = _load("_brief_roofline_consistency", BRIEF_PATH)


# ------------------------------------------------------------------ 造卡

def _card(tmp_path, roof, inputs=None, name="op-x"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "roofline.json").write_text(
        json.dumps(roof, ensure_ascii=False), encoding="utf-8")
    if inputs is not None:
        (card / "roofline_inputs.json").write_text(
            json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
    return card


def _inputs(tf=213.9, measured_us=95.8, basis="same_shape_measured"):
    return {
        "kwargs": {
            "achievable_tf": tf,
            "achievable_basis": basis,
            "achievable_source": "opt-report: 同形状 dense bf16 GEMM graph replay 实测可达",
        },
        "shapes": {"pub-2048": {"M": 2048, "measured_us": measured_us}},
    }


# ══════════════════════════════════════════════════════════════════
# ① 分母优先级（DENOMINATOR_POLICY）
# ══════════════════════════════════════════════════════════════════

def test_denominator_priority_inputs_same_shape_first(tmp_path):
    """四档同时存在时，必须选 rank1（roofline_inputs.same_shape_measured）。"""
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 90.0,
            "achievable_tf_dense_reference": 200.0,
            "achievable_tf_pure_compute": 250.0}
    card = _card(tmp_path, roof, inputs=_inputs(tf=213.9))
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 1, v["denominator"]
    assert v["denominator"]["source"] == "roofline_inputs.kwargs.achievable_tf"
    assert v["denominator"]["quality"] == "authoritative"
    assert v["denominator"]["path"]


def test_denominator_priority_dense_reference_second(tmp_path):
    """没有 roofline_inputs 时选 rank2；新 schema 的 achievable_tf（结构上限）不能当分母。"""
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 90.0,
            "achievable_tf_dense_reference": 213.9,
            "achievable_tf_pure_compute": 250.0,
            "ceiling": {"max_tf_at_current_grid": 90.0}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 2
    assert v["denominator"]["structure_ceiling_tf"] == 90.0


def test_denominator_priority_legacy_old_schema(tmp_path):
    """旧 schema 只有 achievable_tf（= 同形状可达）→ rank3，行为不变。"""
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 213.9,
            "achievable_source": "opt-report 同形状 dense graph replay 实测可达"}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 3
    assert v["denominator"]["quality"] == "authoritative"


def test_denominator_priority_pure_compute_last(tmp_path):
    """只剩纯算力地板时才能用它，且必须标 quality=pure_compute（偏乐观）。"""
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 90.0,
            "achievable_tf_pure_compute": 237.4,
            "ceiling": {"max_tf_at_current_grid": 90.0}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achievable_tf"] == 237.4, v["denominator"]
    assert v["denominator"]["policy_rank"] == 4
    assert v["denominator"]["quality"] == "pure_compute"
    assert any("pure_compute" in w for w in v["warnings"]), v["warnings"]


def test_no_denominator_is_unknown_not_fallback(tmp_path):
    """四档全缺 → 显式 unknown；不许拿标称峰值/历史值凑一个分母。"""
    card = _card(tmp_path, {"shape": "pub-2048", "achieved_tf": 89.67})
    v = PT.roofline_view(card)
    assert v["achievable_tf"] is None
    assert v["util"] is None
    assert v["status"] == "unknown"
    assert v["denominator"]["policy_rank"] is None
    assert any("achievable" in u for u in v["unknown"]), v["unknown"]


# ══════════════════════════════════════════════════════════════════
# ② 一致性断言
# ══════════════════════════════════════════════════════════════════

def _checks(v):
    return {c["id"]: c for c in v["checks"]}


def test_consistency_checks_pass_on_clean_data(tmp_path):
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 213.9, "binding": "occupancy",
            "ceiling": {"max_tf_at_current_grid": 90.0},
            "gap": 2.39, "gaps": {"compute": 0.5808}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    ck = _checks(v)
    for cid in ("achieved_le_ceiling", "ceiling_le_achievable", "util_in_0_1",
                "binding_legal", "denominator_traceable",
                "achieved_matches_compute_gap", "gap_matches_roofline_gap"):
        assert ck[cid]["ok"] is True, (cid, ck[cid])
    assert 0.0 <= v["util"] <= 1.0
    assert v["achieved_tf"] <= v["ceiling_tf"] <= v["achievable_tf"]
    assert v["consistent"] is True


def test_util_out_of_range_is_unknown_not_published(tmp_path):
    """achieved > achievable ⇒ 口径矛盾：util 不许发出去（0≤util≤1 是硬断言）。"""
    roof = {"shape": "pub-2048", "achieved_tf": 300.0,
            "achievable_tf": 200.0}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achieved_tf"] is None, v["achieved"]
    assert v["util"] is None
    assert v["status"] == "unknown"
    assert any("矛盾" in u or "fallback" in u for u in v["unknown"]), v["unknown"]


def test_ceiling_violation_is_reported(tmp_path):
    """achieved > ceiling.max_tf ⇒ 断言必须变红（不静默当作达标）。"""
    roof = {"shape": "pub-2048", "achieved_tf": 150.0,
            "achievable_tf": 213.9,
            "ceiling": {"max_tf_at_current_grid": 100.0}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    ck = _checks(v)
    assert ck["achieved_le_ceiling"]["ok"] is False, ck["achieved_le_ceiling"]
    assert v["consistent"] is False


def test_illegal_binding_is_normalized_to_unknown(tmp_path):
    """binding 非法 → 输出必须是合法枚举里的 `unknown`，并留告警。"""
    roof = {"shape": "pub-2048", "achieved_tf": 89.67,
            "achievable_tf": 213.9, "binding": "grid-quant"}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["binding"] == "unknown"
    assert v["binding_raw"] == "grid-quant"
    assert _checks(v)["binding_legal"]["ok"] is False
    assert any("binding" in w for w in v["warnings"]), v["warnings"]


# ══════════════════════════════════════════════════════════════════
# ③ 现有卡：moe 的冻结数（89.67 / 213.9 / 41.9% / 2.39）
# ══════════════════════════════════════════════════════════════════

def test_real_moe_card_frozen_numbers():
    """真卡必须复现：gemm1 89.67 TF、同形状可达 213.9 TF、达成率 41.9%、差距 2.39×。

    `achieved` 由「同范围实测」重算：FLOPs=8589934592 ÷ measured_us=95.8 µs。
    **不采用** roofline.json 里被混合口径写坏的 54.73（历史漂移值）。
    """
    v = PT.roofline_view(MOE)
    assert v["achieved_tf"] is not None
    assert abs(v["achieved_tf"] - 89.6663) < 0.5, v["achieved"]
    assert v["achieved"]["scope"] == "measured_same_scope"
    assert abs(v["achieved"]["measured_us"] - 95.8) < 1e-6
    assert v["achievable_tf"] == 213.9, v["denominator"]
    assert v["denominator"]["policy_rank"] == 1, v["denominator"]
    assert v["denominator"]["quality"] == "authoritative"
    assert v["ceiling_tf"] == 90.0, v["ceiling"]
    assert abs(v["util"] - 89.6663 / 213.9) < 0.005, v["util"]
    assert abs(v["gap"] - 213.9 / 89.6663) < 0.05, v["gap"]
    assert v["binding"] == "occupancy"
    # 54.73 绝不能被当成 achieved 发布（这正是 ADR-001 要冻掉的漂移值）
    assert abs(v["achieved_tf"] - 54.73) > 1.0, v["achieved"]
    ck = _checks(v)
    for cid in ("achieved_le_ceiling", "ceiling_le_achievable", "util_in_0_1",
                "denominator_traceable", "binding_legal"):
        assert ck[cid]["ok"] is True, (cid, ck[cid])
    # 存量 achieved_tf 若仍是历史值，必须被点名（数据本身不改，但渲染不再消费它）
    stored = (REPO / "Plugins/ops/skills/op-moe-layer-l1/roofline.json")
    stored_tf = json.loads(stored.read_text(encoding="utf-8")).get("achieved_tf")
    if isinstance(stored_tf, (int, float)) and abs(
            stored_tf - v["achieved_tf"]) / v["achieved_tf"] > 0.02:
        assert any("achieved_tf" in w for w in v["warnings"]), v["warnings"]
    assert v["status"] in ("ok", "partial"), v["status"]


def test_existing_cards_satisfy_assertions_when_data_present():
    """仓库里**所有**有数据的卡：util∈[0,1]、binding 合法、分母可追溯、不等式成立。"""
    cards = sorted(p.parent for p in SKILLS.glob("*/roofline.json"))
    assert cards, "仓库里没有任何卡？"
    for card in cards:
        v = PT.roofline_view(card)
        assert v["binding"] in PT.BINDING_VALUES, (card.name, v["binding"])
        if v["util"] is not None:
            assert 0.0 <= v["util"] <= 1.0, (card.name, v["util"])
        if v["achievable_tf"] is not None:
            assert v["denominator"]["source"], card.name
            assert v["denominator"]["path"], card.name
            assert v["denominator"]["quality"], card.name
        a, c, b = v["achieved_tf"], v["ceiling_tf"], v["achievable_tf"]
        if a is not None and c is not None:
            assert a <= c * (1.0 + PT.VIEW_TOL), (card.name, a, c)
        if c is not None and b is not None:
            assert c <= b * (1.0 + PT.VIEW_TOL), (card.name, c, b)


# ══════════════════════════════════════════════════════════════════
# ④ 不 fallback：不一致的存量值必须变成 unknown / 告警
# ══════════════════════════════════════════════════════════════════

def test_inconsistent_stored_achieved_is_not_fallback(tmp_path):
    """54.73 与同范围硬记录 89.67 矛盾且无同范围实测 → unknown，绝不回落 54.73。"""
    roof = {"shape": "pub-2048", "achieved_tf": 54.73,
            "achievable_tf": 213.9,
            "ceiling": {"max_tf_at_current_grid": 90.0,
                        "measured_tf": 89.67}}
    card = _card(tmp_path, roof)
    v = PT.roofline_view(card)
    assert v["achieved_tf"] is None, v["achieved"]
    assert v["util"] is None
    assert v["status"] == "unknown"
    assert any("拒绝" in u or "矛盾" in u or "fallback" in u
               for u in v["unknown"]), v["unknown"]
    assert any("54.73" in w for w in v["warnings"]), v["warnings"]


def test_measured_scope_beats_inconsistent_stored(tmp_path):
    """有同范围 measured_us 时以实测重算为准（89.67），存量 54.73 只告警不消费。"""
    roof = {"shape": "pub-2048", "flops": 8589934592,
            "achieved_tf": 54.73, "achievable_tf": 213.9,
            "ceiling": {"max_tf_at_current_grid": 90.0}}
    card = _card(tmp_path, roof, inputs=_inputs(tf=213.9, measured_us=95.8))
    v = PT.roofline_view(card)
    assert abs(v["achieved_tf"] - 89.6663) < 0.5, v["achieved"]
    assert v["achieved"]["source"] == (
        "roofline_inputs.shapes.<shape>.measured_us")
    assert any("54.73" in w for w in v["warnings"]), v["warnings"]


def test_sync_refuses_cross_scope_ledger(tmp_path):
    """sync 不许「段 FLOPs ÷ 整层账本耗时」：范围不符 → scope-mismatch，不写盘。"""
    roof = {"shape": "pub-2048", "flops": 8589934592,
            "achieved_tf": 89.67, "achievable_tf": 213.9}
    card = _card(tmp_path, roof, inputs=_inputs(tf=213.9, measured_us=95.8))
    (card / "runs/loop").mkdir(parents=True)
    (card / "runs/loop/x.jsonl").write_text(json.dumps({
        "ts": "2026-12-05T03:56:53", "tag": "impl-kpack",
        "decision": "ACCEPTED_NUMERICS_PENDING_E2E",
        "cand_ms": 0.156959, "base_ms": 0.18}) + "\n", encoding="utf-8")
    r = PT.sync_achieved_from_ledger(card)
    assert r["status"] == "scope-mismatch", r
    after = json.loads((card / "roofline.json").read_text(encoding="utf-8"))
    assert after["achieved_tf"] == 89.67, after["achieved_tf"]


# ══════════════════════════════════════════════════════════════════
# ⑤ brief：可及率/差距由同一函数生成
# ══════════════════════════════════════════════════════════════════

def _brief_ctx(card):
    ctx = BRIEF.build_ctx(card)
    return ctx


def test_brief_renders_roofline_view_not_own_math(tmp_path):
    """brief 的可及率/差距必须来自 `perf_targets.roofline_view`（同一函数）。"""
    roof = {"shape": "pub-2048", "flops": 8589934592,
            "achieved_tf": 54.73, "achievable_tf": 213.9,
            "binding": "occupancy",
            "ceiling": {"max_tf_at_current_grid": 90.0}}
    card = _card(tmp_path, roof, inputs=_inputs(tf=213.9, measured_us=95.8))
    ctx = _brief_ctx(card)
    assert isinstance(ctx.get("perf"), dict), ctx.keys()
    view = ctx["perf"]
    assert abs(view["util"] - 89.6663 / 213.9) < 0.005, view["util"]
    lines = BRIEF.render_summary(ctx)
    hit = [ln for ln in lines if "可及率" in ln]
    assert hit, "\n".join(lines)
    line = hit[0]
    assert "41.9%" in line, line
    assert "213.9" in line and ("90" in line), line
    assert "roofline_view" in line, line
    # 54.73 不在可及率行（那是被冻结口径拒绝的历史值）
    assert "54.73" not in line, line


def test_brief_renders_unknown_not_stale_number(tmp_path):
    """数据不足时 brief 必须显式「未知」，不许印一个历史 achieved 数。"""
    roof = {"shape": "pub-2048", "achieved_tf": 54.73,
            "achievable_tf": 213.9,
            "ceiling": {"measured_tf": 89.67}}
    card = _card(tmp_path, roof)
    ctx = _brief_ctx(card)
    lines = BRIEF.render_summary(ctx)
    hit = [ln for ln in lines if "可及率" in ln]
    assert hit, "\n".join(lines)
    assert "可及率 未知" in hit[0], hit[0]
    # 不许把 54.73 当「当前可及率」印出来（25.6% 是它/213.9 的旧比值）；
    # 但它作为「被拒绝的历史值」出现在原因里是**应该的**（可审计）。
    assert "25.6%" not in hit[0] and "25.60%" not in hit[0], hit[0]
    assert "拒绝" in hit[0] or "矛盾" in hit[0], hit[0]
