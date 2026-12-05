#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读多写少提示门：连续读取 ≥25 次还没写/编译 → 拦一次催动手。

attempt-43 实测：第 48 次工具调用才第一次写文件（B 类缺陷）。
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GATE = REPO / "Plugins/ops/hooks/ops_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ops_gate_read_test", str(GATE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _p(cwd, tool, **ti):
    return {"tool_name": tool, "cwd": str(cwd), "tool_input": ti}


def test_block_once_at_25_reads(tmp_path):
    g = _load()
    for i in range(24):
        assert g._read_loop_gate(_p(tmp_path, "Read", file_path="x"))[0] == g.ALLOW
    rc, why = g._read_loop_gate(_p(tmp_path, "Read", file_path="x"))
    assert rc == g.BLOCK and "QUICKSTART" in why, (rc, why)
    # 只拦一次
    assert g._read_loop_gate(_p(tmp_path, "Read", file_path="y"))[0] == g.ALLOW


def test_write_resets_nudge(tmp_path):
    g = _load()
    for _ in range(30):
        g._read_loop_gate(_p(tmp_path, "Read", file_path="x"))
    g._read_loop_gate(_p(tmp_path, "Write", file_path="kernels/moe_ops.cpp",
                           content="x"))
    # 写过之后不再提示
    for _ in range(5):
        assert g._read_loop_gate(_p(tmp_path, "Read", file_path="x"))[0] == g.ALLOW


def test_non_read_tools_allowed(tmp_path):
    """非只读 Bash（无 cat/sed/ls 等）不计入读-loop。"""
    g = _load()
    for _ in range(40):
        assert g._read_loop_gate(
            _p(tmp_path, "Bash", command="python3 x.py --flag"))[0] == g.ALLOW


def test_bash_readonly_counts_as_read(tmp_path):
    """Bash 只读命令也计入读取（attempt-45 前 46 次调用大半是 cat/sed/head）。"""
    g = _load()
    for i in range(24):
        assert g._read_loop_gate(_p(tmp_path, "Bash", command="cat x%d" % i))[0] == g.ALLOW
    rc, why = g._read_loop_gate(_p(tmp_path, "Bash", command="cat x"))
    assert rc == g.BLOCK and "QUICKSTART" in why, (rc, why)


def test_bash_engine_command_not_counted(tmp_path):
    g = _load()
    for _ in range(30):
        c = "python3 loop.py -C . next"
        g._read_loop_gate(_p(tmp_path, "Bash", command=c))
