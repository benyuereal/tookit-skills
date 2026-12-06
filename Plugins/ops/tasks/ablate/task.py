#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ablate —— TaskSpec 声明（P5-A）。

只放**机器契约**：禁止 ``def run()/execute()``、I/O、GPU、网络与 import 副作用；
不写 prompt 正文、不写 instrument（那些在 ``prompts/tasks/ablate.md``，由 loader 注入）。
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
    task_type=TaskType.ABLATE,
    phase=Phase.VERIFY,
    purpose="回答「冠军的哪个改动真有效」：逐项消融并落 runs/ablate 记录",
    upstream=(
        C.ArtifactKind.RECEIPTS,
        C.ArtifactKind.IMPL_CODE,
    ),
    downstream=(
        C.ArtifactKind.ABLATION,
    ),
    tools=(
        ToolBinding("ablate", C.ArtifactKind.ABLATION),
        ToolBinding("att_trace", C.ArtifactKind.ATT),
    ),
    gate="s5_verify_gate",
    hook_gates=(
        "_t2_gate",
        "_t4_report_gate",
        "_evidence_gate",
    ),
    command="python3 -I Plugins/ops/engine/loop.py -C {card} ablate --champion {tag}",
    executor=Executor.AUTO,
    fallback=C.Fallback(retry_max=1, mark_refuted=True),
    retryable=True,
)
