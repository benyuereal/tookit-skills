#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prompt 模板渲染器：模板放 `prompts/*.md`，代码只负责填上下文。

为什么单独一层（业主 2026-11-28）：
  · prompt 是**对外文本**，改一句话就是改契约；放在代码里被 if/else 包着，
    既难读也难对比。
  · 模板用 `{{name}}` 占位，缺的键渲染成空串 —— 没有一堆条件分支。

用法：
    from instrument import render
    text = render("student", card=..., candidate_block=..., ...)
"""
from __future__ import annotations

import re
import shlex
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "prompts"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_CMD_PLACEHOLDER = re.compile(r"\{\{(\w+)(:raw)?\}\}")


@lru_cache(maxsize=1)
def _commands() -> dict:
    import yaml
    return yaml.safe_load((_DIR / "commands.yaml").read_text(encoding="utf-8")) or {}


def command(name: str, /, **ctx) -> str:
    """渲染命令模板（playbook）。`{{key}}` → shlex 转义；`{{key:raw}}` → 原样。"""
    tpl = _commands().get(name)
    if tpl is None:
        raise KeyError("没有命令模板 %r（可选：%s）"
                       % (name, ", ".join(sorted(_commands()))))
    def _sub(m):
        key, raw = m.group(1), bool(m.group(2))
        if key not in ctx:
            raise KeyError("命令模板 %r 缺参数 %r" % (name, key))
        val = str(ctx[key])
        return val if raw else shlex.quote(val)
    return _CMD_PLACEHOLDER.sub(_sub, tpl)


def render(name: str, /, **ctx) -> str:
    """读 `prompts/<name>.md`（带了后缀就按原名，如生成物源码 `.py`），
    把 `{{key}}` 替换成 ctx[key]（缺失 → 空串）。

    **宽松渲染器**：缺键静默变空串。新代码请用下面的 `render_strict`。"""
    fname = name if Path(name).suffix else "%s.md" % name
    tpl = (_DIR / fname).read_text(encoding="utf-8")
    return _PLACEHOLDER.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)


_STRICT = None


def render_strict(name: str, /, **ctx) -> str:
    """**严格**渲染：缺模板 / 缺键 / 语法错 → 抛异常，绝不静默变空串。

    为什么要两个渲染器：上面那个宽松的，缺键只是少一行 —— 对「模板与代码
    漂移」是瞎的。而这些文本是喂给被测 agent 的提示词，少一行就是改
    benchmark，必须炸。

    实现在 `instrument/render.py`（唯一实现 + `--check` CLI）。这里只是一道
    **按路径加载**的门：`engine/*.py` 统一写 `from instrument import
    render_strict`，比每个文件各抄一遍 `spec_from_file_location` 干净。

    **为什么不写成 `from instrument.render import render`**：一旦 `render.py`
    作为子模块被 import，包属性 `instrument.render`（就是上面那个宽松渲染器，
    `prompt.py` / `iterate.py` / `task_split.py` 都在 `from instrument import
    render`）会被**模块对象**顶掉，那些调用会静默拿到模块、一调就 TypeError，
    而且只在特定 import 顺序下才炸。`tests/test_prompt_templates.py` 里有守卫。
    """
    global _STRICT
    if _STRICT is None:
        import importlib.util
        p = Path(__file__).resolve().parent / "render.py"
        spec = importlib.util.spec_from_file_location("_ops_prompt_render", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _STRICT = mod
    return _STRICT.render(name, **ctx)
