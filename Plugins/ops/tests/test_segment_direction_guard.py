#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构性走偏（整层/dense/1.5x）不能封分段方向（attempt-52 实测误封 gemm1）。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/loop.py"

CARD = """directions:
- id: native-kernel-segment
  class: pipeline
  level: P3
  status: open
  refutes: 0
candidates:
- id: impl-hip-gemm1
  variant: impl-hip-gemm1
  level: P3
  direction: native-kernel-segment
  status: pending
"""


def _load():
    spec = importlib.util.spec_from_file_location("_loop_seg_test", str(LOOP))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _card(tmp_path):
    card = tmp_path / "card"
    card.mkdir()
    (card / "candidates.yaml").write_text(CARD, encoding="utf-8")
    return card


def _cands():
    return {"impl-hip-gemm1": {"id": "impl-hip-gemm1", "direction":
                               "native-kernel-segment", "level": "P3",
                               "variant": "impl-hip-gemm1"}}


def test_structural_miss_does_not_seal_segment(tmp_path):
    L = _load()
    card = _card(tmp_path)
    recs = {"impl-hip-gemm1": [{"decision": "REJECTED_NO_GAIN",
                                "reason": "53.0% 劣化 ≥ 1.5x 硬上限，整层换库/dense-N×"}]}
    got = L._bump_direction_refutes(card, _cands(), _cands(), recs,
                                    ["impl-hip-gemm1"])
    assert got == [], got
    assert "refutes: 0" in (card / "candidates.yaml").read_text(encoding="utf-8")


def test_normal_refute_still_bumps(tmp_path):
    L = _load()
    card = _card(tmp_path)
    recs = {"impl-hip-gemm1": [{"decision": "REJECTED_NO_GAIN",
                                "reason": "gemm1 HIP 160us vs Triton 99us，流水未隐藏"}]}
    got = L._bump_direction_refutes(card, _cands(), _cands(), recs,
                                    ["impl-hip-gemm1"])
    assert got and got[0][0] == "native-kernel-segment", got
