#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DISPATCH-9 §2 + §3 的判据回归。

§2 `FAIL:evidence` 是**卡的证据链缺陷**（没有 vendor 基线），不是 agent 的失误
   → NEUTRAL（保住已测数字，但不算 KEEP）；精度破坏仍 REVERT。
§3 `report.md` 是硬交付：KEEP 但没有合格 report → 降 NEUTRAL + `;NO_REPORT`，
   并由引擎兜底渲染骨架（渲染失败只记错误，不改判定）。
"""
import importlib.util
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins/ops/engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CONTRACT = _load("_contract_d9", ENGINE / "contract.py")
ITERATE = _load("_iterate_d9", ENGINE / "iterate.py")
ORCH = _load("_orchestrator_d9", ENGINE / "orchestrator.py")
LEGACY_ITERATE = _load("_iterate_d9_legacy", ENGINE / "iterate.py")

#: 验收给的就是这个路径（技能目录根下的 `.hip`，不是 kernels/ 子目录）。
HIP = ["Plugins/ops/skills/x/a.hip"]


# ---------------------------------------------------------------- §2 判定

def _case_test_fail_evidence_is_neutral():
    """证据缺失是卡的缺陷：记 NEUTRAL，不再把好结果回滚。"""
    assert CONTRACT.decide_verdict(True, -0.5, 0.01, False,
                                   "FAIL:evidence", HIP) == "NEUTRAL"


def _case_test_fail_evidence_unverified_is_neutral():
    """`FAIL:evidence_unverified` 也走同一条（startswith）。"""
    assert CONTRACT.decide_verdict(True, -0.5, 0.01, False,
                                   "FAIL:evidence_unverified", HIP) == "NEUTRAL"


def _case_test_fail_accuracy_still_reverts():
    """精度破坏 = 真失败，必须回滚。"""
    assert CONTRACT.decide_verdict(True, -0.5, 0.01, False,
                                   "FAIL:accuracy", HIP) == "REVERT"


def _case_test_pass_still_keeps():
    """原有行为不变：PASS + 显著收益 → KEEP。"""
    assert CONTRACT.decide_verdict(True, -0.5, 0.01, False, "PASS", HIP) == "KEEP"


def _case_test_noop_is_still_invalid():
    """没改代码仍然是 INVALID_NOOP（判据顺序没被搅乱）。"""
    assert CONTRACT.decide_verdict(True, -0.5, 0.01, False, "PASS", []) == \
        "INVALID_NOOP"


def _case_test_orchestrator_records_evidence_kind():
    """§2.2：evaluate 给的证据种类要落进 IterationRecord.acc（不覆盖已有值）。"""
    class _Backend(ORCH.FakeBackend):
        def eval(self, tag):
            d = super().eval(tag)
            d["acc"] = {}
            d["evidence_kind"] = "self-consistent-only"
            return d

    recs = ORCH.iterate(_Backend(), 1, card="fake")
    assert recs[0].acc.get("evidence_kind") == "self-consistent-only"


# ---------------------------------------------------------------- §3 完整性

def test_keep_without_report_becomes_neutral(tmp_path):
    """KEEP + 无 report.md → NEUTRAL + `;NO_REPORT`，且不判 REVERT。"""
    rec = {"cand_ms": 0.2, "claim": "PASS", "verdict": "KEEP"}
    comp = ITERATE._completeness(tmp_path, rec, "KEEP")
    assert rec["verdict"] == "NEUTRAL"
    assert rec["claim"] == "PASS;NO_REPORT"
    assert comp["report"] is False
    assert comp["deliverable"] is True
    assert "REVERT" not in rec["verdict"]


def test_keep_with_qualified_report_is_not_downgraded(tmp_path):
    """>=200 字节的 report.md 是合格交付，KEEP 不动。"""
    (tmp_path / "report.md").write_text("x" * 250, encoding="utf-8")
    rec = {"cand_ms": 0.2, "claim": "PASS", "verdict": "KEEP"}
    comp = ITERATE._completeness(tmp_path, rec, "KEEP")
    assert rec["verdict"] == "KEEP"
    assert rec["claim"] == "PASS"
    assert comp == {"report": True, "deliverable": True}


def test_tiny_report_is_not_qualified(tmp_path):
    """空/占位 report 不算交付（阈值 200 字节）。"""
    (tmp_path / "report.md").write_text("todo", encoding="utf-8")
    rec = {"cand_ms": 0.2, "claim": "PASS", "verdict": "KEEP"}
    comp = ITERATE._completeness(tmp_path, rec, "KEEP")
    assert comp["report"] is False
    assert rec["verdict"] == "NEUTRAL"


def test_missing_report_gets_engine_skeleton(tmp_path):
    """缺 report 时引擎兜底渲染：成功 → report_rendered，失败 → 错误文本。"""
    run_root = tmp_path / "run"
    run_root.mkdir()
    card = tmp_path / "op-x"
    card.mkdir()
    rec = {"cand_ms": 0.2, "base_ms": 0.3, "claim": "PASS", "verdict": "KEEP",
           "candidate": "c1", "acc": {}, "command": "python3 loop.py run c1"}
    comp = ITERATE._completeness(run_root, rec, "KEEP", card=card)
    assert comp.get("report_rendered") is True or \
        comp.get("report_render_error"), comp
    if comp.get("report_rendered"):
        assert (run_root / "report.md").stat().st_size >= 200
        # 兜底渲染**不能**把降级救回来（agent 自己的 report 才是交付）
        assert rec["verdict"] == "NEUTRAL"
        assert rec["claim"].endswith(";NO_REPORT")


def test_neutral_without_report_is_not_changed(tmp_path):
    """NEUTRAL 本来就不算完成，不需要再降，但完整性照记。"""
    rec = {"cand_ms": None, "claim": "PASS", "verdict": "NEUTRAL"}
    comp = ITERATE._completeness(tmp_path, rec, "NEUTRAL")
    assert rec["verdict"] == "NEUTRAL"
    assert "NO_REPORT" not in (rec.get("claim") or "")
    assert comp["deliverable"] is False




# ---------------------------------------------------------------- 旧 API / HIP 变体（从 test_verdict_semantics.py 合并）
def _case_test_legacy_iterate_decide_verdict_keeps_semantics():
    """旧 API（`engine/iterate.py::decide_verdict`）语义不变：
    证据缺失 NEUTRAL / 精度破坏 REVERT / PASS KEEP。"""
    assert LEGACY_ITERATE.decide_verdict(-0.5, "FAIL", ["evidence"]) == "NEUTRAL"
    assert LEGACY_ITERATE.decide_verdict(-0.5, "FAIL", ["\u7cbe\u5ea6"]) == "REVERT"
    assert LEGACY_ITERATE.decide_verdict(-0.5, "PASS", []) == "KEEP"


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
        ("test_fail_evidence_is_neutral", _case_test_fail_evidence_is_neutral),
        ("test_fail_evidence_unverified_is_neutral", _case_test_fail_evidence_unverified_is_neutral),
        ("test_fail_accuracy_still_reverts", _case_test_fail_accuracy_still_reverts),
        ("test_pass_still_keeps", _case_test_pass_still_keeps),
        ("test_noop_is_still_invalid", _case_test_noop_is_still_invalid),
        ("test_orchestrator_records_evidence_kind", _case_test_orchestrator_records_evidence_kind),
        ("test_legacy_iterate_decide_verdict_keeps_semantics", _case_test_legacy_iterate_decide_verdict_keeps_semantics),
    ])
