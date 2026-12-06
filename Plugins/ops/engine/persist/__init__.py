# -*- coding: utf-8 -*-
"""
engine/persist —— persist 实现分包（P3.4 拆分；门面：`engine/persist.py`）。
"""
from __future__ import annotations

from . import io as _io
from . import assets as _assets
from . import steps_basic as _steps_basic
from . import candidates as _candidates
from . import champion as _champion
from . import base as _base
from . import brief as _brief
from . import readback as _readback
from . import attempt as _attempt
from .attempt import persist_attempt
from .io import PersistError, record_key
from .readback import verify_readback

__all__ = ["PersistError", "persist_attempt", "verify_readback", "record_key"]

# 兼容：旧 persist.py 的 75 个内部符号在本包命名空间平铺可见（门面据此转发）；2026-12-06 起另含 assets.py 的卡资产写回 step。
_SUBMODULES = (_io, _assets, _steps_basic, _candidates, _champion, _base,
               _brief, _readback, _attempt)
for _m in _SUBMODULES:
    for _k, _v in vars(_m).items():
        if not _k.startswith("__"):
            globals().setdefault(_k, _v)
del _m, _k, _v, _SUBMODULES
