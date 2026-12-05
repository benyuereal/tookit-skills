#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""写 candidates.yaml 前 YAML 预校验（attempt-52 自行编坏卡 YAML）。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_yg_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cwd(tmp_path):
    card = tmp_path / "skill/Plugins/ops/skills/op-moe-layer-l1"
    card.mkdir(parents=True)
    (card / "candidates.yaml").write_text(
        "defaults:\n  base: x\ncandidates:\n- id: a\n", encoding="utf-8")
    return tmp_path, card / "candidates.yaml"


def _p(cwd, tool, **ti):
    return {"tool_name": tool, "cwd": str(cwd), "tool_input": ti}


def test_write_invalid_yaml_blocked(tmp_path):
    g = _load()
    cwd, f = _cwd(tmp_path)
    rc, why = g._yaml_guard(_p(cwd, "Write", file_path=str(f),
                               content="candidates:\n- id: a\n  bad: [\n"))
    assert rc == g.BLOCK and "YAML" in why, (rc, why)


def test_edit_breaking_yaml_blocked(tmp_path):
    g = _load()
    cwd, f = _cwd(tmp_path)
    rc, why = g._yaml_guard(_p(cwd, "Edit", file_path=str(f),
                               old_string="- id: a", new_string="- id: a\n bad: ["))
    assert rc == g.BLOCK, (rc, why)


def test_valid_edit_allowed(tmp_path):
    g = _load()
    cwd, f = _cwd(tmp_path)
    rc, why = g._yaml_guard(_p(cwd, "Edit", file_path=str(f),
                               old_string="base: x", new_string="base: y"))
    assert rc == g.ALLOW, (rc, why)
