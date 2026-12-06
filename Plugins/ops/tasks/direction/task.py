#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""direction —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/direction.md``，由 loader 注入）。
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
    task_type=TaskType.DIRECTION,
    phase=Phase.ROUTE,
    purpose="在已证伪方向与候选池约束下选下一方向，并登记可执行候选",
    upstream=(
        C.ArtifactKind.ROOFLINE_SNAPSHOT,
        C.ArtifactKind.PMC,
    ),
    downstream=(
        C.ArtifactKind.DESIGN,
        C.ArtifactKind.ROUTE_DECISION,
    ),
    tools=(
        ToolBinding("explore", None),
        ToolBinding("design_space", C.ArtifactKind.DESIGN),
        ToolBinding("method_options", None),
    ),
    gate="s2_route_gate",
    hook_gates=(
        "_derive_gate",
        "_library_swap_gate",
    ),
    command="python3 -I Plugins/ops/engine/loop.py -C {card} next（先编辑 candidates.yaml 登记方向）",
    executor=Executor.AGENT,
    fallback=C.Fallback(retry_max=2, mark_refuted=True),
    retryable=True,
)
