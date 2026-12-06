#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""playbooks —— 渲染表（B 类文案 / C 类命令模板）的**唯一读取器**。

## 为什么单独一层（CODE-GOV，业主原话）

「ops 下的代码还是很多，很多 if/else 的、用硬编码渲染的（我觉得用 prompt 或者
playbook 渲染会比较好）」

渲染文本是**对外契约**：改一句话就是改行为。它们原来以 200+ 行 dict 字面量 /
11 分支 if-elif 链 / 同一条命令字符串抄 4 遍的形式硬编码在 `engine/plan/*.py`
里 —— 代码与文案混在一起，改文案要改 .py，读代码分不清哪是判据哪是措辞，
同一句话还会在不同文件里漂移成两版。

本模块只做三件事，**没有业务分支**：

  1. `table(name)`   —— 取结构化表（YAML），调用方自己遍历
  2. `command(name)` —— 取命令模板（`playbooks/commands.yaml`），`{{k}}` 走 shlex
  3. `text(name)`    —— 取长文案模板（`prompts/renders/*.md`），`{{k}}` 原样填空

## 模板语法（只有 4 条，够用就不要发明更多）

    {{key}}         变量；`command()` 里 shlex 转义，`text()` 里原样
    {{key:raw}}     原样插入（命令模板里嵌 `&&` / `|` 这类 shell 片段时用）
    {{?key}}        **行级开关**：该 key 为空 → 整行（含换行）消失
    （无 else / 无循环 —— 循环留在代码里，模板只放文本）

`{{?key}}` 是这套机制里唯一"聪明"的地方，值得解释：无它则「阈值/当前/重试」
三行要么写死（空字段会渲染成「阈值：」这种残句，改字节），要么在代码里
`if x: lines.append(...)` —— 又回到硬编码渲染。加了行级开关后，可选行的
**存在性**也由模板决定，代码只提供值。

## 纪律（与 `instrument/render.py` 同一套）

  1. **缺文件 / 缺键 / 解析错 → 抛 `PlaybookError`**，绝不静默变空串。
     静默空串会让「模板与代码漂移」在真臂里表现为「agent 少看到一行提示」，
     成本极高且无人察觉。
  2. 表在进程内缓存（`lru_cache`）；真臂一轮一进程，改模板即生效。
  3. `OPS_PLAYBOOKS_ROOT` 可重定位（部署裁剪 / 测试变异验证用）。

## 目录约定

    Plugins/ops/playbooks/*.yaml       结构化表（五字段文案、problems→修法表、命令模板）
    Plugins/ops/prompts/renders/*.md   长文案（多行、可含可选行）
"""
from __future__ import annotations

import os
import re
import shlex
from functools import lru_cache
from pathlib import Path

__all__ = [
    "PlaybookError",
    "ROOT_ENV",
    "block",
    "command",
    "commands",
    "root",
    "table",
    "tables",
    "template",
    "text",
]

#: 重定位开关（默认 = 本文件所在目录）。
ROOT_ENV = "OPS_PLAYBOOKS_ROOT"

#: 长文案模板目录（`Plugins/ops/prompts/renders`），与本目录同级。
_RENDERS_REL = Path("..") / "prompts" / "renders"

#: 变量：`{{key}}` / `{{key:raw}}`。
_PLACEHOLDER = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)(:raw)?\}\}")

#: 行级开关：`{{?key}}`。
_OPTIONAL_LINE = re.compile(r"\{\{\?([A-Za-z_][A-Za-z0-9_]*)\}\}")


class PlaybookError(RuntimeError):
    """渲染表缺失/损坏/缺键 —— 一律炸，不降级成空串。"""


def root() -> Path:
    """渲染表根目录；`OPS_PLAYBOOKS_ROOT` 非空时以它为准。"""
    raw = str(os.environ.get(ROOT_ENV) or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parent


def renders_root() -> Path:
    """长文案模板根目录（`prompts/renders`）。"""
    return (root() / _RENDERS_REL).resolve()


def _yaml():
    try:
        import yaml
    except ImportError as exc:                       # pragma: no cover - 环境缺依赖
        raise PlaybookError(
            "渲染表是 YAML，需要 PyYAML（`pip install pyyaml`）") from exc
    return yaml


@lru_cache(maxsize=32)
def _load_at(base: str, name: str) -> dict:
    path = Path(base) / ("%s.yaml" % name)
    if not path.is_file():
        raise PlaybookError("渲染表缺失：%s（可用：%s）"
                            % (path, ", ".join(tables(base)) or "无"))
    try:
        doc = _yaml().safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:                         # noqa: BLE001 - yaml 异常族太杂
        raise PlaybookError("渲染表 %s 解析失败：%s" % (path, exc)) from exc
    if not isinstance(doc, dict):
        raise PlaybookError("渲染表 %s 必须是 mapping，实际 %s"
                            % (path, type(doc).__name__))
    return doc


def tables(base=None) -> tuple[str, ...]:
    """可用表名（文件名去后缀，排序）。"""
    d = Path(base) if base is not None else root()
    if not d.is_dir():
        return ()
    return tuple(sorted(p.stem for p in d.glob("*.yaml")))


def table(name: str, *, base=None) -> dict:
    """按名取结构化表。文件缺失 / 非 mapping → PlaybookError。"""
    d = (Path(base) if base is not None else root()).resolve()
    return _load_at(str(d), str(name))


def _render(blob: str, ctx: dict, *, quote: bool, where: str) -> str:
    checked: set = set()

    def _sub(match: re.Match) -> str:
        key, raw = match.group(1), bool(match.group(2))
        if key not in ctx:
            raise PlaybookError("%s 缺参数 %r（已给：%s）"
                                % (where, key, ", ".join(sorted(ctx)) or "无"))
        # **必须** str()：旧渲染是 `"%s" % value`，None 会渲染成 "None"。
        # 这里若把 None 当 ""，等于在「字段缺失」时悄悄改字节。
        value = str(ctx[key])
        return value if (raw or not quote) else shlex.quote(value)

    kept: list[str] = []
    for line in blob.split("\n"):
        drop = False
        for key in _OPTIONAL_LINE.findall(line):
            checked.add(key)
            # 用 **Python 真值**判空（不是 strip）：旧代码是 `if item.get(k):`
            # 决定这一行出不出，字符串的真值语义必须逐字对齐，否则
            # 只含空白的值会从「出这一行」变成「不出」，改字节。
            if not ctx.get(key):
                drop = True
                break
        if drop:
            continue
        kept.append(_OPTIONAL_LINE.sub("", line))
    return _PLACEHOLDER.sub(_sub, "\n".join(kept))


def command(name: str, /, **ctx) -> str:
    """渲染 `commands.yaml` 里的一条命令模板。

    `{{key}}` → shlex 转义后插入；`{{key:raw}}` → 原样。缺表/缺键 → PlaybookError。
    """
    table_doc = table("commands")
    blob = table_doc.get(str(name))
    if not isinstance(blob, str) or not blob.strip():
        raise PlaybookError("没有命令模板 %r（可用：%s）"
                            % (name, ", ".join(sorted(
                                k for k, v in table_doc.items()
                                if isinstance(v, str))) or "无"))
    return _render(blob, ctx, quote=True, where="命令模板 %r" % (name,))


def commands() -> dict:
    """`commands.yaml` 里全部命令模板（浅拷贝，调用方不要改缓存对象）。"""
    return {k: v for k, v in table("commands").items() if isinstance(v, str)}


def template(name: str) -> str:
    """取 `prompts/renders/<name>.md` 原文（未渲染）。"""
    path = renders_root() / ("%s.md" % str(name))
    if not path.is_file():
        raise PlaybookError("长文案模板缺失：%s" % path)
    return path.read_text(encoding="utf-8")


def text(name: str, /, **ctx) -> str:
    """渲染长文案模板；`{{?key}}` 行在 key 为空时整行消失。"""
    return _render(template(name), ctx, quote=False,
                   where="长文案模板 %r" % (name,))


def block(name: str, /, **ctx) -> list[str]:
    """渲染长文案模板并按行返回（去尾部空行，空串行保留为分隔）。"""
    lines = text(name, **ctx).split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    return lines
