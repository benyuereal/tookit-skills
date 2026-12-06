#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""兼容 shim：实现已迁到 `orchestrator.py`（保留一版，旧命令/旧 import 仍可用）。

新代码请直接 `import orchestrator`。导出的名字单源 = `orchestrator.__all__`。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator import *  # noqa: E402,F401,F403

if __name__ == "__main__":
    raise SystemExit(main())
