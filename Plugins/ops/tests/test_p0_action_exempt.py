#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 换库候选豁免「天花板动作类」门。

## 为什么（真臂 attempt-18 实测，2026-12-05）

动态选层把 agent 推到 P0 后，`run p0-swap-aiter-ck-grouped-gemm-moe` 被拒：
「动作类 'route-eval' 不在允许集合 [...] 内（本卡 roofline 判定天花板为 mixed）」。
但 P0 是**换实现栈**（库自带 kernel/实现策略），动作类模型是给改现有 kernel 的
候选用的 —— 对换库不成立（`route_level` 文档也写「P0 不受 class 过滤」）。
结果：动态选层给的路被 run 堵死。

| # | 判据 |
|---|---|
| ① | P0 + direction=swap-library → 豁免（不论 action_class 值） |
| ② | P0 + 声明 library（方向没写 swap-library）→ 也豁免 |
| ③ | 非 P0 的越界 action_class 仍被拒 |
| ④ | 非 P0 缺 action_class 仍被拒；calibration 仍豁免 |
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins" / "ops" / "engine" / "loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_p0act_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()
ALLOWED = {"improve-locality", "pipeline-depth", "precision-drop",
           "raise-concurrency", "raise-issue-rate", "reduce-bytes",
           "reduce-flops", "reuse-across-iter"}


def _d(*cands):
    return {c["id"]: c for c in cands}


def _case_test_p0_swap_library_exempt():
    declared = _d({"id": "p0-swap-aiter-ck-moe", "level": "P0",
                   "direction": "swap-library", "library": "aiter-ck-moe",
                   "action_class": "route-eval"})
    offenders, undeclared = L._ceiling_action_problems(
        declared, ["p0-swap-aiter-ck-moe"], ALLOWED)
    assert offenders == [] and undeclared == [], (offenders, undeclared)


def _case_test_p0_with_library_exempt_even_without_swap_direction():
    declared = _d({"id": "p0-lib", "level": "P0", "direction": "tier",
                   "library": "hipblaslt", "action_class": "route-eval"})
    offenders, undeclared = L._ceiling_action_problems(declared, ["p0-lib"], ALLOWED)
    assert offenders == [] and undeclared == []


def _case_test_non_p0_bad_action_class_still_offends():
    declared = _d({"id": "p2-occ", "level": "P2", "direction": "occupancy",
                   "action_class": "route-eval"})
    offenders, undeclared = L._ceiling_action_problems(declared, ["p2-occ"], ALLOWED)
    assert offenders == [("p2-occ", "route-eval")], offenders


def _case_test_non_p0_missing_action_class_still_rejected():
    declared = _d({"id": "p2-occ", "level": "P2", "direction": "occupancy"})
    offenders, undeclared = L._ceiling_action_problems(declared, ["p2-occ"], ALLOWED)
    assert offenders == [] and undeclared == ["p2-occ"], undeclared


def _case_test_calibration_still_exempt():
    declared = _d({"id": "impl-hip", "level": "P2", "purpose": "calibration"})
    offenders, undeclared = L._ceiling_action_problems(
        declared, ["impl-hip"], ALLOWED)
    assert offenders == [] and undeclared == []


def test_module_cases():
    run_function_cases([
        ("test_p0_swap_library_exempt", _case_test_p0_swap_library_exempt),
        ("test_p0_with_library_exempt_even_without_swap_direction", _case_test_p0_with_library_exempt_even_without_swap_direction),
        ("test_non_p0_bad_action_class_still_offends", _case_test_non_p0_bad_action_class_still_offends),
        ("test_non_p0_missing_action_class_still_rejected", _case_test_non_p0_missing_action_class_still_rejected),
        ("test_calibration_still_exempt", _case_test_calibration_still_exempt),
    ])
