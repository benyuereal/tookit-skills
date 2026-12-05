# -*- coding: utf-8 -*-
"""tools —— 工具的**单一注册表**（`registry.py`）与其派生物的存放目录。

2026-12-06 P0-B 起：MCP 注册 / toolbox 列表 / nextstep 提示 / brief 读数行 /
gate 的 artifact 集合全部从 `registry.py` 派生或对着它校验。本目录不是可安装
包（仓库统一按路径加载，理由见 engine/toolbox.py::_registry 的注释），
`__init__.py` 只是包标记。
"""
