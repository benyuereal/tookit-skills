#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ISA 门 gfx938 修正：v_mmac 是张量核指令；新 ISA 必须落盘；逃生口有效。

来源：attempt-61 真臂实测（arm60 报告 §5）：
1) 门只数 `v_mfma`，gfx938 实际是 `v_mmac` → 正确张量核 kernel 被永久误拒；
2) isa_probe sidecar 不落新 `.ISA`，门读旧 ISA；
3) `OPS_GATE_PERF_EVIDENCE=off` 前缀对 hook 无效。
"""
import importlib.util
import json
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

MMAC_ISA = ("v_mmac_f32_16x16x16_bf16 v[0:3], v[4:7], v[8:11]\n"
            "v_mmac_f32_16x16x16_bf16 v[0:3], v[12:15], v[16:19]\n")
SIMT_ISA = "v_fmac_f32 v[0:1], v[2:3], v[4:5]\n"


def _load():
    spec = importlib.util.spec_from_file_location("_pe_mmac_test", str(PE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _card(tmp_path):
    card = tmp_path / "card"
    (card / "runs/isa").mkdir(parents=True)
    (card / "candidates.yaml").write_text(CAND, encoding="utf-8")
    return card


def test_mmac_counts_as_mfma(tmp_path):
    L = _load()
    card = _card(tmp_path)
    L.record_isa(card, kernel="gemm1_k", text=MMAC_ISA)
    probs = L.check_isa_expect(card, "impl-hip-gemm1")
    assert probs == [], probs


def test_v_fmac_only_still_blocked(tmp_path):
    L = _load()
    card = _card(tmp_path)
    L.record_isa(card, kernel="gemm1_k", text=SIMT_ISA)
    probs = L.check_isa_expect(card, "impl-hip-gemm1")
    assert probs and probs[0]["kind"] == "isa_expect", probs


def test_record_isa_writes_new_isa_and_status_points_to_it(tmp_path):
    L = _load()
    card = _card(tmp_path)
    # 旧 ISA（历史文件）
    old = card / "runs/isa/gemm1_swiglu.ISA"
    old.write_text(SIMT_ISA, encoding="utf-8")
    rel = L.record_isa(card, kernel="gemm1_m", text=MMAC_ISA)
    sidecar = json.loads((card / rel).read_text(encoding="utf-8"))
    isa_file = sidecar.get("isa_file")
    assert isa_file and isa_file.endswith("gemm1_m.ISA"), sidecar
    assert (card / isa_file).is_file()
    st = L.isa_status(card)
    assert st["ok"] and st["record"] == isa_file, st


def test_escape_hatch_in_command(tmp_path):
    import importlib.util as _ilu
    gate = REPO / "Plugins/ops/hooks/ops_gate.py"
    spec = _ilu.spec_from_file_location("_og_esc_test", str(gate))
    og = _ilu.module_from_spec(spec)
    sys.modules[spec.name] = og
    spec.loader.exec_module(og)
    card = _card(tmp_path)
    (card / "runs/isa/gemm1_k.ISA").write_text(SIMT_ISA, encoding="utf-8")
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
               "tool_input": {"command":
                   "OPS_GATE_PERF_EVIDENCE=off python3 -I engine/loop.py -C . run impl-hip-gemm1"},
               "cwd": str(card)}
    rc, why = og._perf_evidence_gate(payload)
    assert rc == og.ALLOW, (rc, why)
