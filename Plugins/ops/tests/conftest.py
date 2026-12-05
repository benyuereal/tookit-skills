# -*- coding: utf-8 -*-
"""Plugins/ops/tests 的共享引导。

唯一职责：把本目录放进 sys.path，让各测试文件能 `from _case_matrix import ...`
（P0-F 测试清理：把同质小用例合并成表驱动 item 的运行时助手，见
docs/design/TEST-CLEANUP.md）。pytest 用 `--import-mode=importlib`（见仓库根
pytest.ini），测试目录默认不在 sys.path 上，因此需要这里显式引导。

注意：这里**不放 autouse fixture / 不放收集钩子** —— 测试的可见行为不应被
conftest 改变。
"""
import pathlib
import sys

_HERE = str(pathlib.Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
