#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pipeline 包：Stage 契约 + Blackboard 骨架（P0-D，**纯新增、不接运行时**）。

本包在 P0-D 只交付「形状」与「渲染」：

- :mod:`pipeline.contracts`  ：ArtifactKind / ArtifactRef / ToolSpec / StageSpec /
  Fallback / Action / BlackboardView（全部可 JSON 往返）
- :mod:`pipeline.blackboard` ：Blackboard + validate() + render(brief/status/stage) 纯函数

**边界**（P0-D 施工纪律，改之前先看 `docs/design/BLACKBOARD-SCHEMA.md`）：

1. 不 import ``Plugins/ops/engine/*``（避免循环依赖；P1 才做只读影子接入）。
2. 渲染不读磁盘、不 print；行数上限见 ``blackboard.VIEW_LINE_LIMITS``（stage ≤60）。
3. 不改 loop / nextstep / persist / hooks / brief，不接 CLI；P0 阶段没有任何人调用本包。

**下一步（P1）**：`brief.py` / `loop.py status` / `stage_prompt.py` 改为调用
``Blackboard.render()`` 做「双渲染 diff=0」对账，开关 ``OPS_BB=0`` 可回旧路。
"""
from __future__ import annotations

from . import blackboard, contracts
from .contracts import SCHEMA_VERSION

__all__ = ["blackboard", "contracts", "SCHEMA_VERSION"]
