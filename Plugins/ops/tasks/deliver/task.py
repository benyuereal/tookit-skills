#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deliver —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/deliver.md``，由 loader 注入）。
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
    task_type=TaskType.DELIVER,
    phase=Phase.SEDIMENT,
    purpose="产出可复现、可 claim 的交付物（bench_std + report）",
    upstream=(
        C.ArtifactKind.VERDICT,
        C.ArtifactKind.BENCH,
    ),
    downstream=(
        C.ArtifactKind.BENCH,
    ),
    tools=(
        ToolBinding("compare_bench", C.ArtifactKind.BENCH),
        ToolBinding("measure_mode", C.ArtifactKind.CALIB),
    ),
    gate="s6_sediment_gate",
    hook_gates=(
        "_sediment_gate",
    ),
    command="python3 -I Plugins/ops/engine/loop.py -C {card} run {tag} --bench-std {card}/results/bench_std.json --report {card}/report.md",
    executor=Executor.AUTO,
    fallback=C.Fallback(retry_max=1, mark_refuted=True),
    retryable=True,
)
