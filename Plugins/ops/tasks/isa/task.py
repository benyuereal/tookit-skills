#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/isa.md``，由 loader 注入）。
import 本模块的唯一结果就是 ``SPEC``；执行归 P5-B 的 executor。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 让本文件既能被 loader 导入，也能被测试单独 import（补齐 Plugins/ops 到 sys.path）。
_OPS = Path(__file__).resolve().parents[2]
if str(_OPS) not in sys.path:
    sys.path.insert(0, str(_OPS))

from pipeline import contracts as C  # noqa: E402
from pipeline.task_registry import (  # noqa: E402
    Executor,
    Phase,
    TaskSpec,
    TaskType,
    ToolBinding,
)


SPEC = TaskSpec(
    task_type=TaskType.ISA,
    phase=Phase.IMPLEMENT,
    purpose="证明声明的 low-level 优化真的进了指令流（ISA 对账）",
    upstream=(
        C.ArtifactKind.IMPL_CODE,
        C.ArtifactKind.BUILD,
    ),
    downstream=(
        C.ArtifactKind.ISA,
        C.ArtifactKind.ISA_SIDECAR,
    ),
    tools=(
        ToolBinding("isa_probe", C.ArtifactKind.ISA),
    ),
    gate="s4_implement_gate",
    hook_gates=(
        "_tool_gate",
        "_perf_evidence_gate",
    ),
    command="MCP `isa_probe(so_path, kernel)`",
    executor=Executor.MCP,
    fallback=C.Fallback(retry_max=2, mark_refuted=True),
    retryable=True,
)
