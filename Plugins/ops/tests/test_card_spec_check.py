#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`card_spec_check` 的判据：既要不漏真问题，也不能有假阳性。

2026-11-30：检查器自己有两处假阳性（fp32/float32 别名、`不归一化` 被当成
归一化），会把**正确的卡**拦掉 —— 所以接成闸门之前先把它们钉死。
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "_card_spec_check", str(REPO / "scripts/card_spec_check.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["_card_spec_check"] = M
spec.loader.exec_module(M)

SPEC = {
    "id": "t", "normalization": "none",
    "inputs": {"gating_output": {"shape": ["M", 64], "dtype": "fp32"}},
    "outputs": {"topk_weights": {"shape": ["M", 8], "dtype": "fp32"},
                "topk_indices": {"shape": ["M", 8], "dtype": "int32"}},
    "consts": {"E": 64, "K": 8},
}

GOOD_MATH = "p = softmax(gating_output); w, i = topk(p, K)；w 不归一化"


def _card(math=GOOD_MATH, dt="float32", e=64, k=8, extra_inputs=()):
    contract = {"math": math,
                "shapes": {"gating_output": ["M", "E"],
                           "topk_weights": ["M", "TOPK"],
                           "topk_indices": ["M", "TOPK"]},
                "dtypes": {"gating_output": dt}}
    for name in extra_inputs:
        contract["shapes"][name] = ["M", 4096]
    shapes = {"s0": {"params": {"E": e, "TOPK": k, "M": 128}}}
    return M.check(SPEC, contract, shapes)


# ---- 假阳性回归（修好之后这三条必须是「无问题」）----
def _case_test_fp32_alias_float32_is_same_dtype():
    assert _card(dt="float32") == []          # 题面 fp32 == 卡 float32
    assert _card(dt="fp32") == []


def _case_test_chinese_negation_is_not_normalization():
    assert _card(math="w 不归一化") == []
    assert _card(math="weights are raw probs; no normalization") == []


def _case_test_k_alias_topk():
    assert _card(k=8) == []                   # 题面 K ↔ 卡 TOPK


# ---- 真阳性（不能因为修假阳性而漏掉）----
def _case_test_reports_extra_gemm_input():
    probs = _card(extra_inputs=("x", "W_gate"))
    assert any("多出输入" in p for p in probs), probs


def _case_test_reports_real_normalization():
    probs = _card(math="w, i = normalize(topk(softmax(g), K))")
    assert any("归一化" in p for p in probs), probs


def _case_test_reports_wrong_expert_count():
    probs = _card(e=128)
    assert any("常量 `E`" in p for p in probs), probs


def _case_test_missing_input():
    contract = {"math": GOOD_MATH, "shapes": {}, "dtypes": {}}
    probs = M.check(SPEC, contract, {})
    assert any("输入缺" in p for p in probs), probs


def test_module_cases():
    run_function_cases([
        ("test_fp32_alias_float32_is_same_dtype", _case_test_fp32_alias_float32_is_same_dtype),
        ("test_chinese_negation_is_not_normalization", _case_test_chinese_negation_is_not_normalization),
        ("test_k_alias_topk", _case_test_k_alias_topk),
        ("test_reports_extra_gemm_input", _case_test_reports_extra_gemm_input),
        ("test_reports_real_normalization", _case_test_reports_real_normalization),
        ("test_reports_wrong_expert_count", _case_test_reports_wrong_expert_count),
        ("test_missing_input", _case_test_missing_input),
    ])
