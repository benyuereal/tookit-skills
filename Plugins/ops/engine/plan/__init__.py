# -*- coding: utf-8 -*-
"""engine/plan —— `nextstep` 判定层（P3.2b）。

包内模块只做「判定/状态/命令生成」，`engine/nextstep.py` 是门面
（public API + 兼容 re-export）。导入约定：包内互相用绝对
`from plan.x import ...`；`engine/` 由本包在 `sys.path` 里兜底。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = str(Path(__file__).resolve().parents[1])
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)
