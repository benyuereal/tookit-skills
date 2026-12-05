#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""同一 loop.py run 重复 ≥3 次 → 提示门拦（attempt-46：被拒 6 次仍原样重试）。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_rr_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _p(cwd, cmd):
    return {"tool_name": "Bash", "cwd": str(cwd),
            "tool_input": {"command": cmd}}


RUN = "python3 -I skill/Plugins/ops/engine/loop.py -C . run impl-hip-native --bench-std results/x.json"


def test_third_repeat_blocks(tmp_path):
    g = _load()
    assert g._repeat_run_gate(_p(tmp_path, RUN))[0] == g.ALLOW
    assert g._repeat_run_gate(_p(tmp_path, RUN))[0] == g.ALLOW
    rc, why = g._repeat_run_gate(_p(tmp_path, RUN))
    assert rc == g.BLOCK and "重复 3 次" in why, (rc, why)


def test_different_run_not_blocked(tmp_path):
    g = _load()
    for _ in range(3):
        g._repeat_run_gate(_p(tmp_path, RUN))
    other = RUN.replace("impl-hip-native", "impl-hip-gemm1")
    assert g._repeat_run_gate(_p(tmp_path, other))[0] == g.ALLOW


def test_non_run_bash_allowed(tmp_path):
    g = _load()
    for _ in range(10):
        assert g._repeat_run_gate(_p(tmp_path, "ls -la"))[0] == g.ALLOW
