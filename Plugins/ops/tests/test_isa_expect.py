#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""候选 isa_expect 对账：有 ISA 不算数，ISA 里必须真有所声明的指令。

来源：2026-12-05 handoff —— attempt-59 拿 v_mfma=0（SIMT FMA，21× 慢）的 ISA
也过了证据门；证据门只要求「有 ISA」，没要求「ISA 支持该做法」。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PE = REPO / "Plugins/ops/engine/perf_evidence.py"

CAND = """candidates:
- id: impl-hip-gemm1
  variant: impl-hip-gemm1
  direction: native-kernel-segment
  level: P3
  isa_expect: ["mfma>=1"]
"""


def _load():
    spec = importlib.util.spec_from_file_location("_pe_isa_test", str(PE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _card(tmp_path, isa_text):
    card = tmp_path / "card"
    (card / "runs/isa").mkdir(parents=True)
    (card / "candidates.yaml").write_text(CAND, encoding="utf-8")
    (card / "runs/isa/gemm1_kernel.ISA").write_text(isa_text, encoding="utf-8")
    return card


MFMA_ISA = "v_mfma_f32_16x16x16_bf16 v[0:3], v[4:7], v[8:11]\nv_mfma_f32_16x16x16_bf16 v[0:3], v[12:15], v[16:19]\n"
SIMT_ISA = "v_fmac_f32 v[0:1], v[2:3], v[4:5]\nv_fmac_f32 v[6:7], v[8:9], v[10:11]\n"


def test_mfma_isa_passes(tmp_path):
    L = _load()
    card = _card(tmp_path, MFMA_ISA)
    assert L.check_isa_expect(card, "impl-hip-gemm1") == []
    # 完整 check 还会要 pmc/trace 等其它证据；这里只断言 isa_expect 未报
    allp = L.check(str(card), "native-kernel-segment", tag="impl-hip-gemm1")
    assert not any(p.get("kind") == "isa_expect" for p in allp), allp


def test_simt_isa_fails(tmp_path):
    L = _load()
    card = _card(tmp_path, SIMT_ISA)
    probs = L.check_isa_expect(card, "impl-hip-gemm1")
    assert probs and probs[0]["kind"] == "isa_expect", probs
    allp = L.check(str(card), "native-kernel-segment", tag="impl-hip-gemm1")
    assert any(p["kind"] == "isa_expect" for p in allp), allp


def test_no_expect_no_problem(tmp_path):
    L = _load()
    card = _card(tmp_path, SIMT_ISA)
    assert L.check_isa_expect(card, "impl-hip-native") == []


def test_expect_parsing(tmp_path):
    L = _load()
    card = _card(tmp_path, MFMA_ISA)
    assert L.isa_expect_for(card, "impl-hip-gemm1") == ["mfma>=1"]
