#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MCP isa_probe 落盘：必须落**真实汇编**，不能把工具 JSON 当 .ISA。

attempt-62 实测：旧实现把 `isa_probe --json` 的 JSON 输出直接写成
`runs/isa/<kernel>.ISA`，门的 isa_histogram 数到的是 JSON 字段而不是本轮
kernel 汇编（轻则读旧证据、重则 SIMT 假放行）。
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRV = REPO / "scripts/mcp_toolbox_server.py"


def _load():
    spec = importlib.util.spec_from_file_location("_mcp_isa_test", str(SRV))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_extracts_real_disasm_from_tool_json(tmp_path):
    M = _load()
    isa = tmp_path / "dump.ISA"
    isa.write_text("v_mmac_f32_16x16x16_bf16 v[0:3], v[4:7], v[8:11]\n",
                   encoding="utf-8")
    out = json.dumps({"kernel": "gemm1_k", "isa_path": str(isa),
                      "claims": {"mfma": 1}})
    text, path = M._isa_text_from_tool_out(out)
    assert "v_mmac" in text and "isa_path" not in text, text[:120]
    assert path == str(isa)


def test_record_writes_real_isa(tmp_path):
    M = _load()
    card = tmp_path / "card"
    (card / "runs/isa").mkdir(parents=True)
    (card / "candidates.yaml").write_text("candidates: []\n", encoding="utf-8")
    so = card / "libfake.so"
    so.write_text("fake", encoding="utf-8")
    isa = card / "real.ISA"
    isa.write_text("v_mmac_f32_16x16x16_bf16 v[0:3]\n", encoding="utf-8")
    out = json.dumps({"kernel": "g1", "isa_path": str(isa)})
    text, path = M._isa_text_from_tool_out(out)
    M._record_isa_evidence(str(so), "g1", text, path)
    written = card / "runs/isa/g1.ISA"
    assert written.is_file()
    assert "v_mmac" in written.read_text(encoding="utf-8")
