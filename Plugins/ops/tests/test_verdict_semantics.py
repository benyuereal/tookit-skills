#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DISPATCH-9：证据缺失（FAIL:evidence）不再 REVERT；精度破坏仍然 REVERT。

同时钉住「HIP 变体注册 ≠ 实现」：`HIP_VARIANTS` 里名字有、`.so` 没有时，
候选仍应可派（否则预登记的 3 条新候选会被 next_candidate 全部跳过）。
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENG = REPO / "Plugins/ops/engine"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, str(ENG / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sys.path.insert(0, str(ENG))
contract = _load("contract")
iterate = _load("iterate")

HIP = "Plugins/ops/skills/fake/kernels/x.hip"


def _case_test_evidence_failure_is_neutral_not_revert():
    assert contract.decide_verdict(True, -0.5, 0.01, False,
                                   "FAIL:evidence", [HIP]) == "NEUTRAL"
    assert iterate.decide_verdict(-0.5, "FAIL", ["evidence"]) == "NEUTRAL"


def _case_test_accuracy_failure_still_reverts():
    assert contract.decide_verdict(True, -0.5, 0.01, False,
                                   "FAIL:accuracy", [HIP]) == "REVERT"
    assert iterate.decide_verdict(-0.5, "FAIL", ["精度"]) == "REVERT"


def _case_test_keep_and_neutral_unchanged():
    assert contract.decide_verdict(True, -0.5, 0.01, False, "PASS", [HIP]) == "KEEP"
    assert contract.decide_verdict(True, 0.0, 0.01, False, "PASS", [HIP]) == "NEUTRAL"
    assert iterate.decide_verdict(-0.5, "PASS", []) == "KEEP"


def test_hip_variant_requires_built_so(tmp_path):
    import backends
    card = tmp_path / "op-fake"
    (card / "kernels").mkdir(parents=True)
    (card / "_common.py").write_text(
        'VARIANTS = ("ref",)\n'
        'HIP_VARIANTS = {"built": ("b.so", "f"), "unbuilt": ("u.so", "g")}\n',
        encoding="utf-8")
    (card / "kernels" / "b.so").write_bytes(b"x")
    b = backends.RealBackend.__new__(backends.RealBackend)
    b.card = card
    got = b._implemented_variants()
    assert "built" in got and "unbuilt" not in got, got


def test_module_cases():
    run_function_cases([
        ("test_evidence_failure_is_neutral_not_revert", _case_test_evidence_failure_is_neutral_not_revert),
        ("test_accuracy_failure_still_reverts", _case_test_accuracy_failure_still_reverts),
        ("test_keep_and_neutral_unchanged", _case_test_keep_and_neutral_unchanged),
    ])
