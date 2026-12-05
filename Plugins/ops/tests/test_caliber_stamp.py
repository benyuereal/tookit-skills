#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""五元组（caliber stamp）的守卫 —— **含变异验证**。

PLAN-CALIBER-STAMP §6 的 V3 是硬要求：把 `iters` 从 50 改成 5 之后，
口径指纹必须变，比较器必须拒收。只写"能通过"的正向断言是不够的：
今天两个守卫（ABBA 的 hcu、模板的 iters）都曾经**静默失效**却全绿。
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "Plugins/ops/engine"))
sys.path.insert(0, str(REPO / "scripts"))

import caliber as CAL  # noqa: E402
from tools import compare_bench as CB  # noqa: E402
import caliber_stamp as CS  # noqa: E402

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases


def _doc(**over):
    """一份最小的、齐全的五元组文档。"""
    base = {
        "caliber": {"mode": "event_batched", "iters": 50, "warmup": 10,
                    "flush": "outside_event_pair", "sync": "end_only",
                    "wrapper": "prebound", "time_source": "cuda_event"},
        "code": {"impl_file": "impl.py", "impl_sha256": "a" * 64, "bench_sha256": "b" * 64},
        "env": {"host": "h", "device": "0", "sclk_mhz": 1200, "sclk_source": "hy-smi",
                "hcu_samples": [0, 1, 0], "torch": "2.11", "hip": "6.3"},
        "window": {"start": "t0", "end": "t1", "duration_s": 60,
                   "contention": "clean", "reason": "ok"},
        "denominator": {"variant": "skillhub-gating", "value_us": 25.8, "stamp_sha256": None},
        "shapes": [{"uuid": "s", "median_ms": 0.033}],
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = dict(base[k], **v)
        else:
            base[k] = v
    # 指纹必须**在覆盖之后**算，否则变异会被旧 sha 掩盖（本条测试自己踩过）
    base["caliber"]["sha256"] = CAL.caliber_fingerprint(base["caliber"])
    return base


# ---------------------------------------------------------------- V3 变异验证

def _case_test_iters_change_changes_fingerprint_and_is_rejected():
    a = _doc()
    b = _doc(caliber={"iters": 5})
    assert a["caliber"]["sha256"] != b["caliber"]["sha256"], \
        "iters 变了指纹却没变 —— 这正是要防的静默失效"
    ok, why = CB.comparable(a, b)
    assert not ok and "口径指纹不同" in why, why


def _case_test_each_fingerprint_field_matters():
    base = _doc()
    for field, val in (("mode", "event_isolated"), ("warmup", 5),
                       ("flush", "inside"), ("sync", "per_call"),
                       ("wrapper", "as-is"), ("time_source", "wall_clock")):
        mut = _doc(caliber={field: val})
        assert mut["caliber"]["sha256"] != base["caliber"]["sha256"], \
            "改 %s 指纹没变" % field


def _case_test_sclk_and_window_are_not_in_fingerprint():
    """指纹只覆盖口径 —— sclk/窗口是 env/window 的判定，不该混进 sha。"""
    a = _doc()
    b = _doc(env={"sclk_mhz": 1350}, window={"duration_s": 999})
    assert a["caliber"]["sha256"] == b["caliber"]["sha256"]


# ---------------------------------------------------------------- 比较器拒收

def _case_test_same_doc_comparable():
    ok, why = CB.comparable(_doc(), _doc())
    assert ok, why


def _case_test_reject_missing_stamp():
    d = _doc()
    del d["caliber"]
    ok, why = CB.comparable(d, _doc())
    assert not ok and "缺五元组" in why


def _case_test_reject_code_md5():
    ok, why = CB.comparable(_doc(), _doc(code={"impl_sha256": "c" * 64}))
    assert not ok and "md5" in why


def _case_test_reject_sclk_over_5pct():
    ok, why = CB.comparable(_doc(), _doc(env={"sclk_mhz": 1350}))
    assert not ok and "sclk" in why
    # 5% 以内仍可比（1200 -> 1230 是 2.5%）
    ok2, _ = CB.comparable(_doc(), _doc(env={"sclk_mhz": 1230}))
    assert ok2


def _case_test_reject_dirty_window():
    ok, why = CB.comparable(_doc(window={"contention": "dirty"}), _doc())
    assert not ok and "不干净" in why


def _case_test_reject_different_denominator():
    ok, why = CB.comparable(_doc(), _doc(denominator={"variant": "aiter"}))
    assert not ok and "分母" in why


def _case_test_strict_requires_short_window():
    ok, why = CB.comparable(_doc(window={"duration_s": 3600}),
                            _doc(window={"duration_s": 3600}), strict=True)
    assert not ok and "--strict" in why


def test_cli_exit_codes(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(_doc()), encoding="utf-8")
    b.write_text(json.dumps(_doc(caliber={"iters": 5})), encoding="utf-8")
    assert CB.main([str(a), str(a)]) == 0
    assert CB.main([str(a), str(b)]) == 1


# ---------------------------------------------------------------- 写入侧

def _case_test_make_stamp_fields():
    stamp = CAL.make_stamp(mode="event_batched", iters=50, warmup=10,
                           impl_sha256="d" * 64, variant="skillhub-gating",
                           base_value_us=25.8, hcu_samples=[0, 1, 0])
    for k in ("caliber", "code", "env", "window", "denominator"):
        assert isinstance(stamp.get(k), dict), k
    assert stamp["caliber"]["sha256"]
    assert stamp["window"]["contention"] == "clean"


def _case_test_make_stamp_flags_dirty_window():
    stamp = CAL.make_stamp(mode="event_batched", iters=50, hcu_samples=[0, 35])
    assert stamp["window"]["contention"] == "dirty"


def _case_test_stamp_problems_reports_missing_pieces():
    d = _doc()
    assert CAL.stamp_problems(d) == []
    d2 = _doc()
    d2["caliber"].pop("sha256")
    assert any("caliber.sha256" in p for p in CAL.stamp_problems(d2))


# ---------------------------------------------------------------- 存量处理

def test_backfill_marks_without_touching_numbers(tmp_path):
    old = {"shapes": [{"uuid": "s", "median_ms": 0.033, "iters": 5}]}
    p = tmp_path / "bench_std.json"
    p.write_text(json.dumps(old), encoding="utf-8")

    assert CS.mark(p) == "stamped"
    d = json.loads(p.read_text())
    assert d["comparable"] is False and d["comparable_reason"] == "pre-stamp"
    assert d["shapes"] == old["shapes"], "回填不许改数字"
    assert CS.mark(p) == "skipped", "第二次应幂等"


def test_backfill_never_touches_stamped_file(tmp_path):
    p = tmp_path / "bench_std.json"
    p.write_text(json.dumps(_doc()), encoding="utf-8")
    before = p.read_text()
    assert CS.mark(p) == "skipped"
    assert p.read_text() == before


def test_module_cases():
    run_function_cases([
        ("test_iters_change_changes_fingerprint_and_is_rejected", _case_test_iters_change_changes_fingerprint_and_is_rejected),
        ("test_each_fingerprint_field_matters", _case_test_each_fingerprint_field_matters),
        ("test_sclk_and_window_are_not_in_fingerprint", _case_test_sclk_and_window_are_not_in_fingerprint),
        ("test_same_doc_comparable", _case_test_same_doc_comparable),
        ("test_reject_missing_stamp", _case_test_reject_missing_stamp),
        ("test_reject_code_md5", _case_test_reject_code_md5),
        ("test_reject_sclk_over_5pct", _case_test_reject_sclk_over_5pct),
        ("test_reject_dirty_window", _case_test_reject_dirty_window),
        ("test_reject_different_denominator", _case_test_reject_different_denominator),
        ("test_strict_requires_short_window", _case_test_strict_requires_short_window),
        ("test_make_stamp_fields", _case_test_make_stamp_fields),
        ("test_make_stamp_flags_dirty_window", _case_test_make_stamp_flags_dirty_window),
        ("test_stamp_problems_reports_missing_pieces", _case_test_stamp_problems_reports_missing_pieces),
    ])
