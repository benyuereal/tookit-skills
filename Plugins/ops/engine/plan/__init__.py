# -*- coding: utf-8 -*-
"""
engine/plan —— `nextstep` 判定层（P3.2b）。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = str(Path(__file__).resolve().parents[1])
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)
