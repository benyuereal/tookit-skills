#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HIP 参数计划必须是**公式推导**，不是预置的优化答案。

业主 2026-12-05：「不要预置答案，但符合流程的是可以的 —— 有一套 hip 模板，
或者根据公式推导出来一个 hip 代码」。

| # | 判据 |
|---|---|
| ① | 从 roofline/PMC/硬件常量推出每线程 VGPR 预算（2 CTA/CU → 64） |
| ② | 推出可行 tile/warps 组合（全部满足驻留约束），不拍脑袋给「答案参数」 |
| ③ | 给出占用率理论上限（2x）而不是某个已调好的实现数字 |
| ④ | 脚本输出明确「不产出优化实现」；候选 means 引用它而非预置参数 |
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
CARD = REPO / "Plugins/ops/skills/op-moe-layer-l1"
SCRIPT = CARD / "kernels/derive_hip_plan.py"


def _load():
    spec = importlib.util.spec_from_file_location("_derive_hip_plan_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


d = _load()


def _card(tmp_path, roof):
    c = tmp_path / "op-x"
    (c / "kernels").mkdir(parents=True)
    (c / "roofline.json").write_text(json.dumps(roof), encoding="utf-8")
    return c


ROOF = {
    "bound": "mixed", "achieved_tf": 89.67, "achievable_tf": 213.9,
    "flops": 8589934592,
    "binding_evidence": {"measured_us": 95.8},
    "pmc_crosscheck": {"arch_vgpr_pmc": 80, "residency_by_vgpr": 4},
    "context": {"tile": {"BM": 128, "BN": 128, "BK": 64, "warps": 8, "stages": 2},
                "launch": {"resident_cta_per_cu": 1, "launch_ctas": 320}},
    "ceiling": {"grid_bound_tf": 133.7, "occupancy_bound_tf": 90.0},
}


def test_vgpr_budget_formula(tmp_path):
    plan = d.derive(_card(tmp_path, ROOF))
    assert plan["measured"]["measured_us"] == 95.8
    t2 = [t for t in plan["residency_targets"] if t["cta_per_cu"] == 2][0]
    # 65536 VGPR/CU ÷ (2 CTA × 512 threads) = 64
    assert t2["vgpr_per_thread_max"] == 64, t2


def test_tile_candidates_fit_target(tmp_path):
    plan = d.derive(_card(tmp_path, ROOF))
    assert plan["tile_candidates"], "应推出可行 tile 组合"
    assert all(c["fits_2_cta_per_cu"] for c in plan["tile_candidates"])


def test_expected_occupancy_bound(tmp_path):
    plan = d.derive(_card(tmp_path, ROOF))
    e = plan["expected"]["residency_2"]
    assert abs(e["ideal_speedup"] - 2.0) < 1e-9, e
    assert e["ideal_us"] == 47.9 or abs(e["ideal_us"] - 47.9) < 0.01, e


def test_discipline_no_baked_answer(tmp_path):
    plan = d.derive(_card(tmp_path, ROOF))
    assert "不产出" in plan["discipline"] or "模板" in plan["discipline"]
    readme = (CARD / "kernels/README.md").read_text(encoding="utf-8")
    assert "不预置答案" in readme
    doc = yaml.safe_load((CARD / "candidates.yaml").read_text(encoding="utf-8"))
    hip = [c for c in doc["candidates"] if str(c.get("id")) == "impl-hip-native"][0]
    means = str(hip.get("means") or "")
    assert "derive_hip_plan" in means, means
    # 具体参数可以有（业主：这类先验可以），但必须标明是「公式推导」来的
    assert "公式推导" in means, means


if __name__ == "__main__":
    import unittest
    unittest.main()
