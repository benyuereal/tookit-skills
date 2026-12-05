#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2>/dev/null 掩盖错误的一次性提示门。

attempt-39/40 实测：`ls /workspace/hbird-gemm 2>/dev/null` 把 Permission denied
吞掉了 → agent 误判参考工程不存在、放弃唯一 HIP 路线。只提醒一次，避免刷屏。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_masked_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load()


def _payload(cwd, cmd):
    return {"tool_name": "Bash", "cwd": str(cwd),
            "tool_input": {"command": cmd}}


def test_blocks_once_then_allows(tmp_path):
    g = _load()
    p = _payload(tmp_path, "ls /workspace/hbird-gemm 2>/dev/null")
    rc, why = g._masked_stderr_gate(p)
    assert rc == g.BLOCK and "2>/dev/null" in why, (rc, why)
    rc2, _ = g._masked_stderr_gate(p)
    assert rc2 == g.ALLOW, "只提醒一次"


def test_plain_command_allowed(tmp_path):
    g = _load()
    rc, _ = g._masked_stderr_gate(_payload(tmp_path, "ls /workspace"))
    assert rc == g.ALLOW


def test_non_bash_allowed(tmp_path):
    g = _load()
    p = {"tool_name": "Read", "cwd": str(tmp_path), "tool_input": {}}
    assert g._masked_stderr_gate(p)[0] == g.ALLOW
