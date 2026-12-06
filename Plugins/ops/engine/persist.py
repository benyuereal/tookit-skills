#!/usr/bin/env python3
"""
persist —— 把一次 attempt 的产物写回仓库级卡片目录（P0 写回通道）。
"""


from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

#: 实现分包目录（P3.4：12 个 write step 已按边界拆到 `engine/persist/`；2026-12-06 补 assets.py 卡资产写回）
_PKG_DIR = _Path(__file__).resolve().parent / "persist"


def _load_package():
    key = "_ops_engine_persist"
    if key in _sys.modules:
        return _sys.modules[key]
    spec = _ilu.spec_from_file_location(
        key, str(_PKG_DIR / "__init__.py"),
        submodule_search_locations=[str(_PKG_DIR)])
    mod = _ilu.module_from_spec(spec)
    _sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _sys.modules.pop(key, None)
        raise
    return mod


_impl = _load_package()
__all__ = list(_impl.__all__)

# 兼容：把实现包的全部符号（含 `_step_*` 等内部函数）平铺回本命名空间 ——
# 旧测试/调用方按 `spec_from_file_location` 装载本文件后仍可 `_step_xxx(...)`。
for _k, _v in vars(_impl).items():
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)
del _k, _v
