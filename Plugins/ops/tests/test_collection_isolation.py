#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""收集隔离回归：同名的两个 `tools` 包不许让全量收集报错。

## 守的是什么（2026-12-06 全量验证的 2 个 NEW 红）

仓库里有两个**同名顶层包**：

* ``Plugins/ops/tools/`` —— ToolRegistry 单一真源（``registry.py``）；
* ``scripts/tools/``     —— 工具实现脚本（``compare_bench`` / ``isa_probe`` / ...）。

``test_bench_std_contract.py`` 在**模块导入期**执行
``sys.path.insert(0, REPO/"scripts")``；pytest 按文件顺序收集时它先于
``test_design_consistency.py`` / ``test_evidence_producers.py``，于是后两者的
``from tools import registry`` 解析到 ``scripts/tools``（没有 registry.py）→
全量 collect 直接 2 errors（单独跑却绿）。这是「顺序依赖型」失败，单个文件
单独跑发现不了。

修法（2026-12-06 VERIFY-FIX）：两个文件改成 ``_fix4_helpers.load_tool_registry()``
按路径加载，与 sys.path 顺序无关。本条用**子进程**复现真实收集顺序，把
「单独跑绿、全量报错」变成可执行回归。
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
_POLLUTER = "Plugins/ops/tests/test_bench_std_contract.py"
_VICTIMS = (
    "Plugins/ops/tests/test_design_consistency.py",
    "Plugins/ops/tests/test_evidence_producers.py",
)


def test_collect_only_survives_sys_path_pollution():
    """污染文件在前 + 两个受害文件在后：collect-only 必须 0 error。"""
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q",
           "-p", "no:cacheprovider", _POLLUTER, *_VICTIMS]
    proc = subprocess.run(
        cmd, cwd=str(REPO), capture_output=True, text=True, timeout=180)
    tail = (proc.stdout or "")[-2000:] + (proc.stderr or "")[-800:]
    assert proc.returncode == 0, (
        "同一批测试按「污染文件在前」收集时报错（顺序依赖回归）：\n" + tail)
    # pytest 的收集错误总结行是「N errors in ...」；用例 id 里也可能含 "error"
    # （如 [invalid:accuracy]），所以只认总结行，不做裸子串匹配。
    assert " errors in " not in (proc.stdout or "").lower(), tail
