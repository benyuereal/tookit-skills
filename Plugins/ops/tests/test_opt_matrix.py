#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""传统优化手段阶梯（opt_matrix）的判据测试。

守什么（业主 2026-12-04 口径）：
  · 「打满即停」铁律：HBM 带宽 / 算力达阈值 → 宣告触顶、停止调优
  · **带宽上限按 M 分档**：M=1 → 95%，M≥160 → 70%，中间梯度
  · 库性能 ≥ 90% 理论极限 → 任务结束
  · 海光 DCU：P2 的 Tiling 搜索近死路 → 默认跳过
  · 判据纪律：算不出来标 unknown，不猜；M 未知用最保守阈值
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


om = _load("_optm_test", ENGINE / "opt_matrix.py")


def _card(tmp_path, roofline=None, name="op-x"):
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if roofline is not None:
        (card / "roofline.json").write_text(json.dumps(roofline), encoding="utf-8")
    return card


# ---------------------------------------------------------------- M 分档

def _case_test_bw_ceiling_is_tiered_by_m():
    """业主口径：M=1 → 95%；M≥160 → 70%；中间是梯度（不是常数）。"""
    assert om.bw_ceiling_for_m(1) == pytest.approx(0.95)
    assert om.bw_ceiling_for_m(8) == pytest.approx(0.90)
    assert om.bw_ceiling_for_m(32) == pytest.approx(0.85)
    assert om.bw_ceiling_for_m(160) == pytest.approx(0.70)
    assert om.bw_ceiling_for_m(2048) == pytest.approx(0.70)
    # 中间插值：16 在 8(90%) 与 32(85%) 之间
    mid = om.bw_ceiling_for_m(16)
    assert 0.85 < mid < 0.90, mid


def _case_test_bw_ceiling_monotone_decreasing():
    vals = [om.bw_ceiling_for_m(m) for m in (1, 4, 8, 16, 32, 64, 160, 1024)]
    assert all(a >= b for a, b in zip(vals, vals[1:])), vals


def _case_test_bw_ceiling_unknown_m_is_most_conservative():
    """M 解析不出来 → 用**最保守（最高）**阈值，不许用最宽松的放行。"""
    assert om.bw_ceiling_for_m(None) == pytest.approx(0.95)
    assert om.bw_ceiling_for_m(0) == pytest.approx(0.95)
    assert om.bw_ceiling_for_m("bad") == pytest.approx(0.95)


def _case_test_same_util_different_m_gives_different_verdict():
    """同一利用率 85%，M=1 未触顶、M=160 已触顶 —— 证明分档不是摆设。"""
    roof = {"bw_gbs": 0.85 * 1730, "peak_bw_gbs": 1730, "bound": "memory"}
    hit_m1, _ = om.at_physical_ceiling(roof, m=1)
    hit_m160, why = om.at_physical_ceiling(roof, m=160)
    assert hit_m1 is False, "M=1 的阈值是 95%，85% 不该判触顶"
    assert hit_m160 is True, "M=160 的阈值是 70%，85% 应判触顶"
    assert "70" in why or "160" in why


# ---------------------------------------------------------------- 触顶判定

def _case_test_physical_ceiling_by_compute_util():
    roof = {"achieved_tf": 160, "achievable_tf": 200, "bound": "compute"}  # 80%
    hit, why = om.at_physical_ceiling(roof, m=2048)
    assert hit is True and "算力" in why


def _case_test_no_ceiling_when_util_low():
    roof = {"achieved_tf": 80, "achievable_tf": 200, "bound": "compute"}
    hit, why = om.at_physical_ceiling(roof, m=2048)
    assert hit is False, why


def _case_test_ceiling_unknown_when_no_data():
    """没有任何利用率数据 → **不判触顶**（不猜），但要标 unknown。"""
    roof = {"bound": "memory"}
    hit, _ = om.at_physical_ceiling(roof, m=160)
    assert hit is False
    u = om.utilizations(roof)
    assert u["bw_util"] is None and u["unknown"]


# ---------------------------------------------------------------- 分层推荐

def test_memory_bound_starts_at_p1(tmp_path):
    card = _card(tmp_path, {"bound": "memory"})
    r = om.recommend_stage(card)
    assert r["stage"] == "P1"
    ids = [a["id"] for a in r["actions"]]
    assert "P1.fusion" in ids


def test_compute_bound_goes_to_p3(tmp_path):
    card = _card(tmp_path, {"bound": "compute", "achieved_tf": 10,
                            "achievable_tf": 200})
    r = om.recommend_stage(card)
    assert r["stage"] == "P3"
    assert any(a["id"].startswith("P3.") for a in r["actions"])


def test_unknown_bound_starts_at_p0(tmp_path):
    card = _card(tmp_path, {})
    r = om.recommend_stage(card)
    assert r["stage"] == "P0"
    assert any(a["id"] == "P0.gap-decompose" for a in r["actions"])


def test_hygon_skips_p2_tiling(tmp_path):
    """海光 DCU：P2 的 Tiling 搜索近死路 → 默认跳过（业主明确）。"""
    card = _card(tmp_path, {"bound": "memory", "arch": "gfx938"})
    r = om.recommend_stage(card)
    assert r["hygon"] is True
    assert "P2.tiling" in r["skip"]
    assert all(a["id"] != "P2.tiling" for a in r["actions"])


def test_lib_at_90pct_stops(tmp_path):
    card = _card(tmp_path, {"bound": "compute"})
    r = om.recommend_stage(card, lib_perf=0.92, theoretical_limit=1.0)
    assert r["stage"] == "stop" and r["ceiling"] is True
    assert "90" in r["reason"] or "理论极限" in r["reason"]


def test_traditional_plan_shape(tmp_path):
    card = _card(tmp_path, {"bound": "memory"})
    p = om.traditional_plan(card)
    for k in ("card", "stage", "reason", "ceiling", "hygon",
              "skipped", "unknown", "util", "steps"):
        assert k in p, k
    assert isinstance(p["steps"], list)


# ---------------------------------------------------------------- 与晋级的关系

def test_ceiling_blocks_escalation(tmp_path):
    """触顶 → 不该再晋级 P 层（应 stop/sediment 收尾）。"""
    roof = {"bound": "memory", "bw_gbs": 0.99 * 1730, "peak_bw_gbs": 1730}
    card = _card(tmp_path, roof)
    blocked, why = om.ceiling_blocks_escalation(card)
    assert blocked is True
    assert "不应再晋级" in why


def test_no_block_when_not_ceiling(tmp_path):
    card = _card(tmp_path, {"bound": "memory"})
    blocked, _ = om.ceiling_blocks_escalation(card)
    assert blocked is False


# ---------------------------------------------------------------- 每个 M 档的阈值都在

def _case_test_every_stage_has_stop_condition():
    """矩阵的每一层、每个动作都必须有止损条件（不许「一直调下去」）。"""
    for lv, st in om.STAGES.items():
        assert st.get("actions"), lv
        for a in st["actions"]:
            assert str(a.get("stop") or "").strip(), (lv, a.get("id"))


def test_module_cases():
    run_function_cases([
        ("test_bw_ceiling_is_tiered_by_m", _case_test_bw_ceiling_is_tiered_by_m),
        ("test_bw_ceiling_monotone_decreasing", _case_test_bw_ceiling_monotone_decreasing),
        ("test_bw_ceiling_unknown_m_is_most_conservative", _case_test_bw_ceiling_unknown_m_is_most_conservative),
        ("test_same_util_different_m_gives_different_verdict", _case_test_same_util_different_m_gives_different_verdict),
        ("test_physical_ceiling_by_compute_util", _case_test_physical_ceiling_by_compute_util),
        ("test_no_ceiling_when_util_low", _case_test_no_ceiling_when_util_low),
        ("test_ceiling_unknown_when_no_data", _case_test_ceiling_unknown_when_no_data),
        ("test_every_stage_has_stop_condition", _case_test_every_stage_has_stop_condition),
    ])
