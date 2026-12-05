#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""写 kernel 路径守卫：写到卡外目录要拦（attempt-44 实测写错地方）。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_wp_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cwd(tmp_path):
    skills = tmp_path / "skill" / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
    skills.mkdir(parents=True)
    (skills / "contract.yaml").write_text("op: t\n", encoding="utf-8")
    (tmp_path / "skill" / "Plugins" / "ops" / "engine").mkdir(parents=True)
    return tmp_path


def _p(cwd, raw):
    return {"tool_name": "Write", "cwd": str(cwd),
            "tool_input": {"file_path": str(raw), "content": "x"}}


def test_blocks_wrong_root_path(tmp_path):
    g = _load()
    cwd = _cwd(tmp_path)
    wrong = cwd / "kernels" / "moe_ops.cpp"
    rc, why = g._write_path_gate(_p(cwd, wrong))
    assert rc == g.BLOCK and "正确路径" in why, (rc, why)
    assert "skill/Plugins/ops/skills/op-moe-layer-l1/kernels" in why.replace("\\", "/")


def test_allows_card_path(tmp_path):
    g = _load()
    cwd = _cwd(tmp_path)
    ok = cwd / "skill/Plugins/ops/skills/op-moe-layer-l1/kernels/moe_ops.cpp"
    assert g._write_path_gate(_p(cwd, ok))[0] == g.ALLOW


def test_allows_non_kernel_path(tmp_path):
    g = _load()
    cwd = _cwd(tmp_path)
    assert g._write_path_gate(_p(cwd, cwd / "report.md"))[0] == g.ALLOW
