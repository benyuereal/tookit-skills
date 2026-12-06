#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pipeline 包：契约 + Blackboard 骨架 + 门判定层（**不接运行时**）。

本包只交付「形状」「渲染」「门判定」：

- :mod:`pipeline.contracts`  ：ArtifactKind / ArtifactRef / ToolSpec / StageSpec /
  Fallback / Action / BlackboardView（全部可 JSON 往返）
- :mod:`pipeline.blackboard` ：Blackboard + validate() + render(brief/status/stage) 纯函数
- :mod:`pipeline.gates`      ：GateResult / GATES（7 个纯谓词）/ HOOK_GATE_HINTS /
  evaluate_gate（P2-B stage 机删除后迁出的门判定层，见 docs/design/DELSTAGE.md）

**边界**（P0-D 施工纪律，改之前先看 `docs/design/BLACKBOARD-SCHEMA.md`）：

1. 不 import ``Plugins/ops/engine/*``（避免循环依赖；P1 才做只读影子接入）。
2. 渲染不读磁盘、不 print；行数上限见 ``blackboard.VIEW_LINE_LIMITS``（stage ≤60）。
3. 不改 loop / nextstep / persist / hooks / brief，不接 CLI；P0 阶段没有任何人调用本包。

**下一步（P1）**：`brief.py` / `loop.py status` / `stage_prompt.py` 改为调用
``Blackboard.render()`` 做「双渲染 diff=0」对账，开关 ``OPS_BB=0`` 可回旧路。
"""
from __future__ import annotations

from . import blackboard, contracts, gates
from .contracts import SCHEMA_VERSION

__all__ = ["blackboard", "contracts", "gates", "SCHEMA_VERSION"]
