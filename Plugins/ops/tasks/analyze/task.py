#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/analyze.md``，由 loader 注入）。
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
    task_type=TaskType.ANALYZE,
    phase=Phase.PROFILE,
    purpose="把「为什么慢」变成可复核画像：roofline 三数 + binding + 归因证据",
    upstream=(
        C.ArtifactKind.SPEC,
    ),
    downstream=(
        C.ArtifactKind.ROOFLINE_SNAPSHOT,
        C.ArtifactKind.PMC,
        C.ArtifactKind.TRACE,
        C.ArtifactKind.ISA,
    ),
    tools=(
        ToolBinding("kernel_trace", C.ArtifactKind.TRACE),
        ToolBinding("pmc_counters", C.ArtifactKind.PMC),
        ToolBinding("isa_probe", C.ArtifactKind.ISA),
    ),
    gate="s1_profile_gate",
    hook_gates=(
        "_perf_evidence_gate",
        "_evidence_gate",
    ),
    command="python3 -I Plugins/ops/skills/op-roofline/derive.py <model> -C <card> --shape <shape>",
    executor=Executor.AUTO,
    fallback=C.Fallback(retry_max=1, mark_refuted=True),
    retryable=True,
)
