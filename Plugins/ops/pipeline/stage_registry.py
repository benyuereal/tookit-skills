#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage_registry —— **兼容 shim**（DEPRECATED，只为旧 import 路径续命一版）。

## 为什么还留着这个文件

P2-B 的 stage 机（7 个 ``StageSpec`` 装配 / ``StageId`` 工具别名 / scheduler
桥 / prompt 映射）已随 v2 设计删除（删除清单与回滚见
``docs/design/DELSTAGE.md``）。其中只有「gate id → 纯谓词」这部分仍被
``task_registry`` 与测试消费，已**原样搬进** :mod:`pipeline.gates`。

本文件只剩一版 re-export，保证仍在旧路径上取门的调用方不炸：

    from pipeline.stage_registry import GATES, HOOK_GATE_HINTS, GateResult

新代码请直接 ``from pipeline import gates``。本 shim 不提供任何 stage 机 API
（``SPECS`` / ``BY_ID`` / ``next_stage`` / ``STAGE_TO_TASK_TYPE`` 等已删除，
访问会 ``AttributeError`` —— 故意不保留，避免 stage 契约层复活）。

``shadow._stage_spec()`` 对 ``pipeline.stage_registry`` 是**可选探测**：找不到
StageSpec 注册表 API 时降级为 ``stage_spec=None``（P0-D 行为，渲染 ``—``），
不会把 shim 误当成注册表。
"""

from __future__ import annotations

from .gates import (
    GATES,
    HOOK_GATE_HINTS,
    GateResult,
    achieved_ratio_target,
    evaluate_gate,
    s0_intake_gate,
    s1_profile_gate,
    s2_route_gate,
    s3_select_plan_gate,
    s4_implement_gate,
    s5_verify_gate,
    s6_sediment_gate,
)

__all__ = [
    "GATES",
    "HOOK_GATE_HINTS",
    "GateResult",
    "achieved_ratio_target",
    "evaluate_gate",
    "s0_intake_gate",
    "s1_profile_gate",
    "s2_route_gate",
    "s3_select_plan_gate",
    "s4_implement_gate",
    "s5_verify_gate",
    "s6_sediment_gate",
]
