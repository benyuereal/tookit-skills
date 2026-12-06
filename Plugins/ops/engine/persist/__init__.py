# -*- coding: utf-8 -*-
"""engine/persist —— persist 实现分包（P3.4 拆分；门面：`engine/persist.py`）。

模块分层（依赖自上而下，无环）：

    io.py           常量 / PersistError / 原子写读 / 时间戳 / 去重键 / tag
    assets.py       卡资产写回（contract.yaml / *_adapter.py）
    steps_basic.py  账本·receipts·沉淀·知识·roofline 五类基础写回
    candidates.py   候选/方向/证伪合并 + overlay 写回 + 自动候选条目
    champion.py     B4 冠军变体源码持久化（复制 + 注册 + _common.py 只追加）
    base.py         base 晋升 / ACCEPTED 变体 / promote_accepted
    brief.py        brief auto 区 + faststart 行动块
    readback.py     写回后读回验证（证据，不是写回）
    attempt.py      13 步落盘编排入口 persist_attempt（12 步 + 卡资产）

兼容层：`engine/persist.py` 按路径加载本包并把**全部符号平铺回旧命名空间**
（测试/旧调用方仍按 `persist._step_*` 访问）。本包不读 CLI 参数、不写 stdout。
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
