# -*- coding: utf-8 -*-
"""算子优化的工具脚本统一目录（2026-12-05）。

17 个引擎工具（`engine/toolbox.py::TOOLS`）的实现都在这里，
MCP 包装（`scripts/mcp_toolbox_server.py`）也从这里加载。
刻意与 `scripts/` 顶层分开：顶层是引擎/流水线脚本，这里是**给 agent 用的工具**。
"""
