#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3 的账：`sync_atlas_comparison` 把实测写成 `last_verdict.comparison`。

判据（PLAN-D-EXEC §2）：
  · 只写 `event_isolated` 且有 base/cand 数的记录
  · `baseline_role` **必须**来自 variants.yaml 的真实 role，不许硬编码
  · role 是 `correctness_only` / 缺失 / 不认识 → 一律不写（fail-closed）
  · 没有 atlas 卡 → 不写
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import yaml

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]


def _load_loop():
    spec = importlib.util.spec_from_file_location(
        "_loop_atlas_cmp", str(REPO / "Plugins/ops/engine/loop.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _card(root: Path, variants, bench_args=None, name="op-demo") -> Path:
    d = root / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "variants.yaml").write_text(
        yaml.safe_dump({"variants": variants}, allow_unicode=True), encoding="utf-8")
    cand = {"defaults": {"bench_args": bench_args or ["--base", "lightop-x"]},
            "candidates": [], "directions": [], "refuted": []}
    (d / "candidates.yaml").write_text(
        yaml.safe_dump(cand, allow_unicode=True), encoding="utf-8")
    return d


def _atlas(root: Path, cid="demo", extra=None) -> Path:
    d = root / "atlas"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"id": cid,
           "semantics": {"formula": "y = op(x)",
                         "inputs": ["x (M,H)"],
                         "outputs": ["y (M,H)"],
                         "traffic_passes": {"reads": 1, "writes": 1}},
           "last_verdict": {"verdict": "adopt"}}
    doc.update(extra or {})
    (d / ("%s.yaml" % cid)).write_text(
        yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return d


REC = {"tag": "cand-1", "measure_mode": "event_isolated",
       "base_ms": 0.2030, "cand_ms": 0.1210, "decision": "ACCEPTED_BITEXACT",
       "significant": True, "ts": "2026-11-29T10:00:00"}


class TestAtlasComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_loop()

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    # ---- 正向
    def _case_test_writes_role_from_variants_not_hardcoded(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = _atlas(self.tmp)
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertTrue(ok, why)
        d = yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))
        comp = d["last_verdict"]["comparison"]
        self.assertEqual(comp["baseline"], "lightop-x")
        self.assertEqual(comp["baseline_role"], "competitor")
        self.assertEqual(comp["cand_us"], 121.0)
        self.assertEqual(comp["base_us"], 203.0)

    def _case_test_role_follows_variants_when_not_competitor(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "same_family"}])
        adir = _atlas(self.tmp)
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertTrue(ok, why)
        comp = yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))[
            "last_verdict"]["comparison"]
        self.assertEqual(comp["baseline_role"], "same_family")

    def _case_test_baseline_name_from_bench_args(self):
        card = _card(self.tmp, [{"name": "aiter-norm", "role": "primary"}],
                     bench_args=["--shape", "s0", "--base", "aiter-norm"])
        adir = _atlas(self.tmp)
        ok, _ = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertTrue(ok)
        comp = yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))[
            "last_verdict"]["comparison"]
        self.assertEqual(comp["baseline"], "aiter-norm")
        self.assertEqual(comp["baseline_role"], "primary")

    # ---- 反向（fail-closed）
    def _case_test_skips_non_event_isolated(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = _atlas(self.tmp)
        rec = dict(REC, measure_mode="back_to_back")
        ok, why = self.m.sync_atlas_comparison(card, rec, atlas_dir=adir)
        self.assertFalse(ok)
        self.assertIn("不可 claim", why)
        self.assertNotIn("comparison",
                         yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))
                         ["last_verdict"])

    def _case_test_skips_correctness_only_baseline(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "correctness_only"}])
        adir = _atlas(self.tmp)
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertFalse(ok)
        self.assertIn("correctness_only", why)

    def _case_test_skips_unknown_role_instead_of_guessing(self):
        card = _card(self.tmp, [{"name": "someone-else", "role": "competitor"}])
        adir = _atlas(self.tmp)
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertFalse(ok)
        self.assertIn("role", why)

    def _case_test_skips_without_numbers(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = _atlas(self.tmp)
        ok, why = self.m.sync_atlas_comparison(
            card, dict(REC, cand_ms=None), atlas_dir=adir)
        self.assertFalse(ok)
        self.assertIn("base_ms/cand_ms", why)

    def _case_test_skips_without_atlas_card(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "competitor"}])
        empty = self.tmp / "atlas-empty"
        empty.mkdir()
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=empty)
        self.assertFalse(ok)
        self.assertIn("没有 atlas 卡", why)

    def _case_test_atomic_write_leaves_no_tmp(self):
        card = _card(self.tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = _atlas(self.tmp)
        self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertEqual(list(adir.glob("*.tmp")), [])

    def test_cases_matrix(self):
        run_unittest_cases(self)


if __name__ == "__main__":
    unittest.main()


class TestNoOverwrite(unittest.TestCase):
    """已有 comparison 的卡不许覆盖（atlas 是人策展的，可能含块标量与多字段）。"""

    @classmethod
    def setUpClass(cls):
        cls.m = _load_loop()

    def test_existing_comparison_is_not_overwritten(self):
        import tempfile, shutil
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        card = _card(tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = tmp / "atlas"; adir.mkdir()
        curated = {"last_verdict": {"comparison": {
            "baseline": "lightop-x", "baseline_role": "competitor",
            "baseline_impl": "curated_impl", "cand_us": 180.5, "base_us": 201.9,
            "ratio": 0.894, "reproduce_note": "人写的复现说明"}}}
        (adir / "demo.yaml").write_text(
            yaml.safe_dump(curated, allow_unicode=True, sort_keys=False),
            encoding="utf-8")
        ok, why = self.m.sync_atlas_comparison(card, dict(REC), atlas_dir=adir)
        self.assertFalse(ok)
        self.assertIn("不覆盖", why)
        comp = yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))[
            "last_verdict"]["comparison"]
        self.assertEqual(comp["baseline_impl"], "curated_impl")
        self.assertEqual(comp["ratio"], 0.894)


# ── E27 写入口：forbidden 基线 / 访存口径（2026-12-05 silu-mul 实测）──
def _case_test_forbidden_torch_baseline_refused():
    """role=competitor 的 torch-* 基线也要拒（打赢未优化参考没有工程意义）。"""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    try:
        card = _card(tmp, [{"name": "torch-native", "role": "competitor"}],
                     bench_args=["--base", "torch-native"])
        adir = _atlas(tmp)
        ok, why = TestAtlasComparison.m.sync_atlas_comparison(
            card, dict(REC), atlas_dir=adir)
        assert not ok, why
        assert "forbidden" in why.lower() or "E27" in why, why
        doc = yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))
        assert "comparison" not in (doc.get("last_verdict") or {}), doc
    finally:
        __import__("shutil").rmtree(tmp, ignore_errors=True)


def _case_test_comparison_includes_inputs_outputs():
    """写 comparison 时必须带访存口径 inputs/outputs（E27）。"""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    try:
        card = _card(tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = _atlas(tmp)
        ok, why = TestAtlasComparison.m.sync_atlas_comparison(
            card, dict(REC), atlas_dir=adir)
        assert ok, why
        lv = (yaml.safe_load((adir / "demo.yaml").read_text(encoding="utf-8"))
              .get("last_verdict") or {})
        assert lv.get("inputs") == ["x (M,H)"], lv
        assert lv.get("outputs") == ["y (M,H)"], lv
        assert lv.get("comparison", {}).get("baseline") == "lightop-x", lv
    finally:
        __import__("shutil").rmtree(tmp, ignore_errors=True)


def _case_test_comparison_refused_without_semantics():
    """卡没有 semantics（跨实现比较没访存口径）→ fail-closed 不写。"""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    try:
        card = _card(tmp, [{"name": "lightop-x", "role": "competitor"}])
        adir = tmp / "atlas"
        adir.mkdir()
        (adir / "demo.yaml").write_text(
            yaml.safe_dump({"id": "demo", "last_verdict": {"verdict": "adopt"}}),
            encoding="utf-8")
        ok, why = TestAtlasComparison.m.sync_atlas_comparison(
            card, dict(REC), atlas_dir=adir)
        assert not ok, why
        assert "semantics" in why, why
    finally:
        __import__("shutil").rmtree(tmp, ignore_errors=True)


def test_module_cases():
    run_function_cases([
        ("test_forbidden_torch_baseline_refused", _case_test_forbidden_torch_baseline_refused),
        ("test_comparison_includes_inputs_outputs", _case_test_comparison_includes_inputs_outputs),
        ("test_comparison_refused_without_semantics", _case_test_comparison_refused_without_semantics),
    ])
