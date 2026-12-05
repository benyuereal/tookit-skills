# -*- coding: utf-8 -*-
"""engine/persist —— persist 实现分包（P3.4 分化中；门面：`engine/persist.py`）。

模块分层见 `docs/design/P3-SPLIT-PLAN.md` §5.2；依赖自上而下无环。
"""
from __future__ import annotations

from . import io as _io
from . import steps_basic as _steps_basic
from . import candidates as _candidates
from . import champion as _champion
from . import brief as _brief
from . import base as _base
from . import readback as _readback
from .readback import verify_readback
from .io import PersistError, record_key

__all__ = ['PersistError', 'record_key']

# 兼容：已搬走的内部符号在包命名空间平铺可见（门面据此转发）。
_SUBMODULES = (
    _io, _steps_basic, _candidates, _champion,
    _brief, _base, _readback,
)
for _m in _SUBMODULES:
    for _k, _v in vars(_m).items():
        if not _k.startswith("__"):
            globals().setdefault(_k, _v)
del _m, _k, _v, _SUBMODULES
