#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts 侧的模板渲染器（与 Plugins/ops/instrument 同语义）。

文本放 `scripts/templates/<name>.md`（`name` 自带后缀时按原名读，
如 `adapter.py` 读 `scripts/templates/adapter.py`，不拼 `.md`），
`{{key}}` 占位，缺键 → 空串。
与 engine 侧共用同一套约定，避免每个脚本各写一份 append 墙。
"""
from __future__ import annotations

import re
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "templates"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def render(name: str, /, **ctx) -> str:
    """`{{key}}` 占位替换。`name` 带后缀（如 `adapter.py`）就按原名读，
    否则补 `.md` —— 生成物源码（HIP/Python/shell）也要能放进 templates/。

    `name` 是**仅位置**参数：生成物模板自身也可能有 `{{name}}` 占位
    （如 adapter.py），调用方要能同时传 `name="demo"` 进上下文。"""
    fname = name if Path(name).suffix else "%s.md" % name
    tpl = (_DIR / fname).read_text(encoding="utf-8")
    return _PLACEHOLDER.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)
