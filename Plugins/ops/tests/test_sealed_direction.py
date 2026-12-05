#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""已封方向过滤：`next` 不许派 `run` 方向预算门必拒的候选。

## 为什么（真臂 attempt-26 实测，2026-12-05 08:21）

persist 恢复 attempt-25 登记时把 `structure-residency` 连同 refutes=2/exhausted
写回；但 `next` 仍点名让 agent「实现 impl-w16」（该方向已封）→ `run` 必拒 →
agent 白写一遍实现、测不了。这是「next 派必拒指令」的又一实例。

| # | 判据 |
|---|---|
| ① | status=exhausted 或 refutes≥2 的方向 → sealed |
| ② | 未封方向（refutes<2 且 open）不在集合里 |
| ③ | 无 directions 字段 → 空集合（不猜） |
"""
import importlib.util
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


esc = _load("_esc_sealed_test", "escalation.py")


def _case_test_sealed_direction_rules():
    doc = {"directions": [
        {"id": "structure-residency", "status": "exhausted", "refutes": 2},
        {"id": "barrier-width", "status": "open", "refutes": 2},
        {"id": "occupancy", "status": "open", "refutes": 1},
        {"id": "baseline", "status": "open", "refutes": 0},
    ]}
    got = esc.sealed_direction_ids(doc)
    assert got == {"structure-residency", "barrier-width"}, got
    assert "occupancy" not in got, "refutes=1 还没封（上限 2）"


def _case_test_no_directions_is_empty():
    assert esc.sealed_direction_ids({}) == set()
    assert esc.sealed_direction_ids({"candidates": []}) == set()


def _case_test_bad_refutes_does_not_seal():
    doc = {"directions": [{"id": "x", "status": "open", "refutes": "abc"}]}
    assert esc.sealed_direction_ids(doc) == set()


def test_module_cases():
    run_function_cases([
        ("test_sealed_direction_rules", _case_test_sealed_direction_rules),
        ("test_no_directions_is_empty", _case_test_no_directions_is_empty),
        ("test_bad_refutes_does_not_seal", _case_test_bad_refutes_does_not_seal),
    ])
