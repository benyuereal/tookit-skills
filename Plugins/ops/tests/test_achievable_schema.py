#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""roofline schema 兼容：`achievable_tf` 的含义变了，消费者必须跟。

## 为什么（真臂 attempt-19 实测，2026-12-05：整卡被误判物理触顶）

derive 改判后，新 roofline 写成：

```json
"achieved_tf": 89.67,
"achievable_tf": 90.0,                       // 同**结构**实测上限（= ceiling.occupancy_bound_tf）
"achievable_tf_dense_reference": 213.9       // 同**形状** dense 实测可达（达成率分母）
```

旧消费者仍拿 `achievable_tf` 当分母 → `compute_util = 89.67/90 = 99.6%`
→ `at_physical_ceiling` 判「物理触顶」→ 整卡停止优化（真实 Claude 因此没跑 P0）。

| # | 判据 |
|---|---|
| ① | 新 schema：分母取 dense_reference（达成率 41.9%，不是 99.6%） |
| ② | 新 schema：`at_physical_ceiling` 不判触顶；`perf_targets` verdict=short |
| ③ | 旧 schema（只有 achievable_tf）行为不变 |
| ④ | 两者都缺 → unknown，不猜 |
"""
import importlib.util
import json
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, str(ENGINE / fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


om = _load("_om_schema_test", "opt_matrix.py")
pt = _load("_pt_schema_test", "perf_targets.py")
esc = _load("_esc_schema_test", "escalation.py")
ns = _load("_ns_schema_test", "nextstep.py")

NEW_ROOF = {
    "bound": "mixed", "binding": "occupancy",
    "achieved_tf": 89.67,
    "achievable_tf": 90.0,
    "achievable_tf_dense_reference": 213.9,
    "ceiling": {"kind": "cta_per_cu_bound", "max_tf_at_current_grid": 90.0,
                "occupancy_bound_tf": 90.0},
    "gap": 2.39, "gap_kind": "advisory",
}
OLD_ROOF = {"bound": "mixed", "binding": "occupancy",
            "achieved_tf": 89.67, "achievable_tf": 213.9}


def _card(tmp_path, roof, name="op-moe-layer-l1"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    (card / "roofline.json").write_text(json.dumps(roof), encoding="utf-8")
    (card / "shapes.yaml").write_text(
        "pub-2048:\n  params:\n    M: 2048\n    N: 4096\n    K: 2048\n",
        encoding="utf-8")
    return card


# ── ① 分母选择 ──────────────────────────────────────────────────
def _case_test_reference_prefers_dense_reference():
    r = om.achievable_reference(NEW_ROOF)
    assert r["tf"] == 213.9 and r["basis"] == "achievable_tf_dense_reference"
    assert r["structure_ceiling_tf"] == 90.0


def _case_test_reference_old_schema_falls_back():
    r = om.achievable_reference(OLD_ROOF)
    assert r["tf"] == 213.9 and r["basis"] == "achievable_tf"
    assert r["structure_ceiling_tf"] is None


def _case_test_reference_missing_is_none():
    r = om.achievable_reference({"achieved_tf": 89.67})
    assert r["tf"] is None


# ── ② 新 schema 下 util / 触顶 / 目标 都正常 ─────────────────────
def _case_test_utilizations_use_dense_reference():
    u = om.utilizations(NEW_ROOF)
    assert abs(u["compute_util"] - 89.67 / 213.9) < 1e-6, u
    assert any("dense_reference" in s for s in u["source"]), u["source"]


def _case_test_new_schema_is_not_physical_ceiling():
    blocked, why = om.at_physical_ceiling(NEW_ROOF)
    assert blocked is False, why


def test_perf_targets_short_not_ceiling(tmp_path):
    card = _card(tmp_path, NEW_ROOF)
    ev = pt.evaluate(card)
    assert ev["verdict"] == "short", (ev.get("verdict"), ev.get("note"))
    ar = ev["actual"].get("achieved_ratio")
    assert ar is not None and abs(ar - 89.67 / 213.9) < 1e-6, ev.get("actual")
    assert ev["ceiling"]["hit"] is False


def test_escalation_ratio_and_not_blocked(tmp_path):
    card = _card(tmp_path, NEW_ROOF)
    bn = esc._bottleneck(card)
    assert not bn.get("ceiling"), bn
    assert abs(bn.get("achieved_ratio", 0) - 89.67 / 213.9) < 1e-6, bn
    r = esc.route_level(card)
    assert not r.get("blocked"), r


def test_route_eval_hint_still_needed(tmp_path):
    card = _card(tmp_path, NEW_ROOF)
    hint = ns._route_eval_hint(card)
    assert hint.get("needed") is True, hint
    assert abs(hint.get("ratio", 0) - 89.67 / 213.9) < 1e-3, hint


# ── ④ 旧 schema 行为不变 ─────────────────────────────────────────
def _case_test_old_schema_utilization_unchanged():
    u = om.utilizations(OLD_ROOF)
    assert abs(u["compute_util"] - 89.67 / 213.9) < 1e-6
    assert any(s.endswith("achievable_tf") for s in u["source"])


# ══════════════════════════════════════════════════════════════════
# ⑤ 分母质量门：diag 下界不能用来判「达标」（真臂 attempt-27 教训）
# ══════════════════════════════════════════════════════════════════
#
# attempt-27 的 roofline 把 achievable 写成 131.3 TF（来源 torch matmul [diag]，
# 未调优实现的下界），于是 93.47/131.3 = 71% → 判 met；而卡片
# roofline_inputs.json 的权威同形状可达是 213.9（graph replay 实测）→
# 真实达成率 43.7%（short）。用下界当分母会把「还有 3 倍空间」做成「已达标」。

DIAG_ROOF = dict(NEW_ROOF)
DIAG_ROOF["achieved_tf"] = 93.47
DIAG_ROOF["achievable_tf"] = 131.3
DIAG_ROOF["achievable_tf_dense_reference"] = None
DIAG_ROOF["achievable_source"] = ("measured same-shape dense bf16 GEMM "
                                  "0.0654ms => 131.3 TF (torch matmul, [diag])")


def _card_with_inputs(tmp_path, roof, inputs_tf=213.9):
    card = _card(tmp_path, roof)
    (card / "roofline_inputs.json").write_text(json.dumps({
        "kwargs": {"achievable_tf": inputs_tf,
                   "achievable_basis": "same_shape_measured",
                   "achievable_source": "opt-report: 同形状 dense graph replay 实测可达"},
    }), encoding="utf-8")
    return card


def test_diag_denominator_replaced_by_authoritative_inputs(tmp_path):
    card = _card_with_inputs(tmp_path, DIAG_ROOF)
    ref = om.achievable_reference(DIAG_ROOF, card_dir=card)
    assert abs(ref["tf"] - 213.9) < 1e-9, ref
    assert "roofline_inputs" in ref["basis"], ref
    ev = pt.evaluate(card)
    assert ev["verdict"] == "short", (ev.get("verdict"), ev.get("note"))
    assert ev.get("denominator_quality") == "authoritative", ev.get("denominator_quality")
    ar = ev["actual"].get("achieved_ratio")
    assert ar is not None and abs(ar - 93.47 / 213.9) < 1e-6, ar


def test_diag_denominator_without_inputs_cannot_conclude_met(tmp_path):
    """没有权威 inputs 时，下界分母的达成率只是上界 → 不许判 met（降 unknown）。"""
    roof = dict(DIAG_ROOF)
    roof["achieved_tf"] = 100.0        # 100/131.3 = 76% ≥ 70%，看着"达标"
    card = _card(tmp_path, roof)
    ev = pt.evaluate(card)
    assert ev.get("denominator_quality") == "lower_bound", ev.get("denominator_quality")
    # 其它维度缺数据时 verdict 本来就会 unknown；关键是**不许 met**、
    # 且分母质量必须标成 lower_bound（可审计）。
    assert ev["verdict"] != "met", ev.get("verdict")


def test_module_cases():
    run_function_cases([
        ("test_reference_prefers_dense_reference", _case_test_reference_prefers_dense_reference),
        ("test_reference_old_schema_falls_back", _case_test_reference_old_schema_falls_back),
        ("test_reference_missing_is_none", _case_test_reference_missing_is_none),
        ("test_utilizations_use_dense_reference", _case_test_utilizations_use_dense_reference),
        ("test_new_schema_is_not_physical_ceiling", _case_test_new_schema_is_not_physical_ceiling),
        ("test_old_schema_utilization_unchanged", _case_test_old_schema_utilization_unchanged),
    ])
