#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""implement —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/implement.md``，由 loader 注入）。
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
    task_type=TaskType.IMPLEMENT,
    phase=Phase.IMPLEMENT,
    purpose="按 plan 落地最小改动实现，注册 variant，并自证 ISA 期望",
    upstream=(
        C.ArtifactKind.ROUTE_DECISION,
        C.ArtifactKind.PLAN,
    ),
    downstream=(
        C.ArtifactKind.IMPL_CODE,
        C.ArtifactKind.BUILD,
        C.ArtifactKind.ISA_SIDECAR,
    ),
    tools=(
        ToolBinding("derive_hip_plan", C.ArtifactKind.PLAN),
        ToolBinding("isa_probe", C.ArtifactKind.ISA),
        ToolBinding("ablate", C.ArtifactKind.ABLATION, required=False),
    ),
    gate="s4_implement_gate",
    hook_gates=(
        "_tool_gate",
        "_perf_evidence_gate",
    ),
    command="写 impl 并注册 variant → python3 -I Plugins/ops/engine/loop.py -C {card} run {tag}",
    executor=Executor.AGENT,
    fallback=C.Fallback(retry_max=2, mark_refuted=True),
    retryable=True,
)
