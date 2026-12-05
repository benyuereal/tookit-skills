#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""champion 重测守卫：重测冠军（即使换弱 base）不产生新结论。

## 为什么（定时巡检 attempt-41 实测，2026-12-05）

attempt-41 仍执行 `run impl-kpack --base-impl lightop-1000-128`：
champion 对弱基线必然「大幅加速」，但比账本 champion 并不更快。
旧 `_self_compare_problem` 只在没有显式 base 时拦截 → 被 `--base-impl` 绕开。
现按 champion tag 拦截：purpose=calibration 或 --force 才放行（认证用途）。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("_loop_champ_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load()
CH = "impl-kpack"


def test_champion_rerun_blocked():
    why = L._champion_remeasure_problem(
        [CH], {CH: {"purpose": "performance"}}, CH)
    assert why and "冠军" in why, why


def test_calibration_allowed():
    assert L._champion_remeasure_problem(
        [CH], {CH: {"purpose": "calibration"}}, CH) == ""


def test_force_allowed():
    assert L._champion_remeasure_problem(
        [CH], {CH: {"purpose": "performance"}}, CH, force=True) == ""


def test_non_champion_allowed():
    assert L._champion_remeasure_problem(
        ["impl-new"], {"impl-new": {"purpose": "performance"}}, CH) == ""


def test_no_champion_no_problem():
    assert L._champion_remeasure_problem([CH], {}, "") == ""
