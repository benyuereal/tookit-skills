# -*- coding: utf-8 -*-
"""Plugins/ops/hooks 的共享引导。

hooks 侧测试也要 `from _case_matrix import ...`（P0-F 清理把同质 hook 用例合并成
表驱动 item，运行时助手与 Plugins/ops/tests 共用一份）。单独跑 hooks 目录时
tests/conftest.py 不会被加载，所以这里同样把 tests 目录放进 sys.path。
"""
import pathlib
import sys

_TESTS = str(pathlib.Path(__file__).resolve().parent.parent / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
