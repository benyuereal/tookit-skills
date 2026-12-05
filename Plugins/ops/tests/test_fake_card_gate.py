#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""禁止把任务名当卡目录（attempt-50：自建 skills/op-moe-layer-l1-opt 绕过门禁）。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_fc_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cwd(tmp_path):
    skills = tmp_path / "skill/Plugins/ops/skills"
    (skills / "op-moe-layer-l1").mkdir(parents=True)
    (skills / "op-moe-layer-l1-opt").mkdir(parents=True)
    return tmp_path, skills


def _p(cwd, tool, **ti):
    return {"tool_name": tool, "cwd": str(cwd), "tool_input": ti}


def test_blocks_run_in_task_named_dir(tmp_path):
    g = _load()
    cwd, skills = _cwd(tmp_path)
    cmd = ("python3 -I skill/Plugins/ops/engine/loop.py -C "
           "skill/Plugins/ops/skills/op-moe-layer-l1-opt run x")
    rc, why = g._fake_card_gate(_p(cwd, "Bash", command=cmd))
    assert rc == g.BLOCK and "正确卡目录" in why, (rc, why)


def test_allows_canonical_card(tmp_path):
    g = _load()
    cwd, _ = _cwd(tmp_path)
    cmd = ("python3 -I skill/Plugins/ops/engine/loop.py -C "
           "skill/Plugins/ops/skills/op-moe-layer-l1 run x")
    assert g._fake_card_gate(_p(cwd, "Bash", command=cmd))[0] == g.ALLOW


def test_blocks_write_into_fake_card(tmp_path):
    g = _load()
    cwd, skills = _cwd(tmp_path)
    target = skills / "op-moe-layer-l1-opt" / "baselines" / "impl-gate.py"
    target.parent.mkdir(parents=True)
    rc, why = g._fake_card_gate(_p(cwd, "Write", file_path=str(target)))
    assert rc == g.BLOCK and "op-moe-layer-l1" in why, (rc, why)
