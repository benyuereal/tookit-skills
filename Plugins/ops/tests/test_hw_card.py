#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""硬件卡（`op-roofline/tools/hw_card.py`）与工作流上下文的守卫。

## 为什么（2026-12-05 的真冲突）

同一天出现过三个 bf16 峰值：`constants` 的 **279**（1.35 GHz 实测）、由 fp8 560÷2
推出的 **280**（被标成 nominal）、业主口径 **「300 多」**。
根因不是谁算错，而是**常数手抄且没记时钟档**。

本文件守四条：
| # | 判据 |
|---|---|
| ① | 硬件卡从本机读，**每项带 source/caliber**；读不到写 null + 原因，不猜 |
| ② | nominal（峰值档）与 at_current_clock（当前 DPM 折算）必须按 sclk 比例算 |
| ③ | 与 constants/业主口径的冲突**并列记录**（resolved/open），不覆盖、不平均 |
| ④ | 上下文进 `derive`/`perf_targets` 时 **v1 不改判据**（只展示） |
"""
import importlib.util
import json
import sys
from pathlib import Path

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
TOOLS = OPS / "skills" / "op-roofline" / "tools"
ENGINE = OPS / "engine"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hw = _load("_hw_card_test", TOOLS / "hw_card.py")
derive = _load("_derive_hw_test", OPS / "skills" / "op-roofline" / "derive.py")
pt = _load("_pt_hw_test", ENGINE / "perf_targets.py")


#: 本机真实量级（2026-12-05 probe_peak）；测试用固定值避免受现场 DPM 影响。
PROBE = {"values": {
    "cu_count": {"value": 64, "unit": "CU", "source": "probed"},
    "wave_size": {"value": 64, "unit": "lane/wave", "source": "probed"},
    "sclk_ghz": {"value": 1.2, "unit": "GHz", "source": "probed",
                 "supported_ghz": [0.6, 1.0, 1.15, 1.2, 1.35, 1.6]},
    "sclk_peak_ghz": {"value": 1.6, "unit": "GHz", "source": "probed"},
    "mclk_mhz": {"value": 875.0, "unit": "MHz", "source": "probed"},
    "l2_mb": {"value": 8.0, "unit": "MB", "source": "probed"},
    "lds_per_cu_kb": {"value": 64, "unit": "KB/CU", "source": "probed"},
    "bf16_matrix_peak_tflops": {"value": 330.3, "unit": "TFLOPS",
                                "source": "handwritten",
                                "basis": "标定 25.2 MFMA/cyc …× 1.6 GHz"},
    "hbm_peak_bw_gbs": {"value": None, "unit": "GB/s", "source": "probed"},
}}
IDENT = {"did": "1d94:6430", "bus": "0000:9f:00.0", "arch": "gfx938",
         "product_torch": "BW1101", "product_kb": "BW1100", "mem_gb": 144.0,
         "driver": "6.4.0", "vbios": "6.314", "warnings": []}
TIERS = {"bf16_achievable": {"tf": 279, "clock_ghz": 1.35,
                             "caliber": "achievable", "status": "measured",
                             "source": "constants.compute.bf16_gemm_peak_tf"},
         "owner_bf16_claim": {"tf": 300, "status": "unverified",
                              "source": "constants.owner_claim"}}


def _build(monkeypatch, **over):
    monkeypatch.setattr(hw, "_probe_json", lambda: (over.get("probe", PROBE), ""))
    monkeypatch.setattr(hw, "_identity", lambda: dict(over.get("ident", IDENT)))
    monkeypatch.setattr(hw, "_constants_tiers",
                        lambda: dict(over.get("tiers", TIERS)))
    return hw.build_card()


# ── ① 结构 + provenance ──────────────────────────────────────────────
def test_card_has_required_sections(monkeypatch):
    c = _build(monkeypatch)
    assert c["kind"] == "hardware_card"
    for k in ("device", "clock", "compute_tiers", "bandwidth",
              "conflicts", "provenance"):
        assert k in c, k
    assert c["device"]["did"] == "1d94:6430"
    assert c["device"]["cu"] == 64
    assert c["provenance"]["probe_json_sha256"]
    assert c["provenance"]["script_sha256"]


# ── ② 时钟换算是核心：nominal@峰值档 → current@DPM ─────────────────
def _case_test_clock_scaling():
    c = _build_plain()
    nom = c["compute_tiers"]["nominal_matrix_peak"]
    cur = c["compute_tiers"]["at_current_clock"]
    assert nom["tf"] == 330.3 and nom["at_clock_ghz"] == 1.6
    assert cur["tf"] == round(330.3 * 1.2 / 1.6, 1) == 247.7
    assert cur["at_clock_ghz"] == 1.2


def _build_plain():
    """不依赖 pytest fixture 的版本（monkeypatch 用不上时用直接替换）。"""
    orig = (hw._probe_json, hw._identity, hw._constants_tiers)
    hw._probe_json = lambda: (PROBE, "")
    hw._identity = lambda: dict(IDENT)
    hw._constants_tiers = lambda: dict(TIERS)
    try:
        return hw.build_card()
    finally:
        hw._probe_json, hw._identity, hw._constants_tiers = orig


# ── ③ 冲突并列：三个数自洽（业主 300+ / 实测 279@1.35 / nominal 330@1.6）──
def _case_test_conflicts_resolved_by_clock():
    c = _build_plain()
    ids = {x["id"]: x for x in c["conflicts"]}
    assert ids["owner-claim-vs-probe"]["status"] == "resolved"
    assert "1.6" in ids["owner-claim-vs-probe"]["why"]
    assert ids["constants-vs-probe"]["status"] == "resolved"
    assert "0.1" in ids["constants-vs-probe"]["why"]


def _case_test_product_name_conflict_is_recorded_not_guessed():
    c = _build_plain()
    pn = [x for x in c["conflicts"] if x["id"] == "product-name"]
    assert pn and pn[0]["status"] == "open"
    assert "BW1101" in pn[0]["why"] and "BW1100" in pn[0]["why"]


# ── ④ 上下文接入：derive 的纯函数 + perf_targets 读卡 ────────────────
def _case_test_derive_hardware_context_is_record_only():
    ctx = derive._hardware_context({"kind": "hardware_card", "_file": "x.json",
                                    "device": {"arch": "gfx938"},
                                    "clock": {}, "compute_tiers": {}})
    assert ctx["card_file"] == "x.json"
    assert "v1 只记录" in ctx["note"], ctx["note"]


def test_perf_targets_hardware_context_reads_fixture(tmp_path):
    card = _build_plain()
    card["_file"] = "fixture.json"
    (tmp_path / "fixture.json").write_text(
        json.dumps(card, ensure_ascii=False), encoding="utf-8")
    got = pt.hardware_context(base=tmp_path)
    assert got["nominal_tf"] == 330.3
    assert got["at_current_tf"] == 247.7
    assert got["achievable_tf"] == 279
    assert pt.hardware_context(base=tmp_path / "empty") == {}


def test_hardware_context_does_not_change_verdict(tmp_path):
    """上下文只展示，不改判据：把卡塞进 fixture 目录后 verdict 不变。"""
    real = Path(str(OPS / "skills" / "op-moe-layer-l1"))
    before = pt.evaluate(real)["verdict"]
    card = _build_plain()
    (tmp_path / "f.json").write_text(json.dumps(card, ensure_ascii=False),
                                     encoding="utf-8")
    # 临时把模块级 HW_DIR 指向 fixture → 仍不改 verdict
    old = pt.HW_DIR
    pt.HW_DIR = tmp_path
    try:
        after = pt.evaluate(real)["verdict"]
    finally:
        pt.HW_DIR = old
    assert before == after


def test_module_cases():
    run_function_cases([
        ("test_clock_scaling", _case_test_clock_scaling),
        ("test_conflicts_resolved_by_clock", _case_test_conflicts_resolved_by_clock),
        ("test_product_name_conflict_is_recorded_not_guessed", _case_test_product_name_conflict_is_recorded_not_guessed),
        ("test_derive_hardware_context_is_record_only", _case_test_derive_hardware_context_is_record_only),
    ])
