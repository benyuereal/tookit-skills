#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""card —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/card.md``，由 loader 注入）。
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
    task_type=TaskType.CARD,
    phase=Phase.INTAKE,
    purpose="建/修复卡面：题面、形状、基准、基线可复核且可 claim",
    upstream=(
        C.ArtifactKind.SPEC,
    ),
    downstream=(
        C.ArtifactKind.SPEC,
        C.ArtifactKind.BASELINE_RECEIPT,
    ),
    tools=(
        ToolBinding("card_doctor", None),
        ToolBinding("measure_mode", C.ArtifactKind.CALIB),
        ToolBinding("check_expect", None),
    ),
    gate="s0_intake_gate",
    hook_gates=(
        "_fake_card_gate",
        "_read_loop_gate",
    ),
    command="python3 -I scripts/op_bootstrap.py -C <card> --from-task <task>",
    executor=Executor.AUTO,
    fallback=C.Fallback(retry_max=1, stop=True),
    retryable=True,
)
