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
def test_reference_prefers_dense_reference():
    r = om.achievable_reference(NEW_ROOF)
    assert r["tf"] == 213.9 and r["basis"] == "achievable_tf_dense_reference"
    assert r["structure_ceiling_tf"] == 90.0


def test_reference_old_schema_falls_back():
    r = om.achievable_reference(OLD_ROOF)
    assert r["tf"] == 213.9 and r["basis"] == "achievable_tf"
    assert r["structure_ceiling_tf"] is None


def test_reference_missing_is_none():
    r = om.achievable_reference({"achieved_tf": 89.67})
    assert r["tf"] is None


# ── ② 新 schema 下 util / 触顶 / 目标 都正常 ─────────────────────
def test_utilizations_use_dense_reference():
    u = om.utilizations(NEW_ROOF)
    assert abs(u["compute_util"] - 89.67 / 213.9) < 1e-6, u
    assert any("dense_reference" in s for s in u["source"]), u["source"]


def test_new_schema_is_not_physical_ceiling():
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
def test_old_schema_utilization_unchanged():
    u = om.utilizations(OLD_ROOF)
    assert abs(u["compute_util"] - 89.67 / 213.9) < 1e-6
    assert any(s.endswith("achievable_tf") for s in u["source"])
