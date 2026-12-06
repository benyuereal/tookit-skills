#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]

def _abs_path(raw: str) -> str:
    text = str(raw or "").strip()
    if not text or Path(text).is_absolute():
        return text
    candidate = _REPO_ROOT / text
    return str(candidate) if candidate.exists() else text

__all__ = [
    "COMMAND_VARS",
    "VAR_RE",
    "command_vars",
    "render_command",
    "unfilled_placeholders",
    "validate_template",
]

VAR_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")

COMMAND_VARS: tuple[str, ...] = (
    "card",
    "shape",
    "tag",
    "task",
    "phase",
    "model",
    "control",
    "candidate",
    "champion",
    "changes",
)

RUNTIME_VARS: frozenset[str] = frozenset(
    {"tag", "model", "control", "candidate", "champion", "changes"}
)

def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)

def _value(raw: Any) -> str:
    if raw is None:
        return ""
    return str(getattr(raw, "value", raw)).strip()

def command_vars(bb: Any = None, task_spec: Any = None) -> dict[str, str]:
    card_spec = _field(bb, "spec", None)
    shapes = _field(card_spec, "shapes", ()) or ()
    shape = _value(shapes[0]) if isinstance(shapes, (list, tuple)) and shapes else ""
    task_type = _value(_field(task_spec, "task_type", ""))
    phase = _value(_field(task_spec, "phase", ""))
    return {
        "card": _abs_path(_value(_field(card_spec, "path", ""))),
        "shape": shape,
        "task": task_type,
        "phase": phase,
        "tag": _value(_field(bb, "tag", "")),
        "model": _value(_field(card_spec, "model", "")),
        "control": _value(_field(bb, "control", "")),
        "candidate": _value(_field(bb, "candidate", "")),
        "champion": _value(_field(bb, "champion", "")),
        "changes": _value(_field(bb, "changes", "")),
    }

def render_command(template: Any, bb: Any = None, task_spec: Any = None) -> str:
    text = _value(template)
    if not text:
        return ""
    variables = command_vars(bb, task_spec)

    def _substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        value = variables.get(name, "")
        return value if value else match.group(0)

    return VAR_RE.sub(_substitute, text)

def unfilled_placeholders(command: str) -> tuple[str, ...]:
    found: list[str] = []
    for match in VAR_RE.finditer(str(command or "")):
        token = "{%s}" % match.group(1)
        if token not in found:
            found.append(token)
    return tuple(found)

def validate_template(template: str) -> list[str]:
    problems: list[str] = []
    text = str(template or "")
    if not text.strip():
        return ["command 不能为空（auto 任务必须有可执行命令；agent/mcp 也要给说明）"]
    if "\n" in text or "\r" in text:
        problems.append("command 必须单行")
    legacy = re.findall(r"<([A-Za-z_][\w.-]*)>", text)
    if legacy:
        problems.append(
            "占位符必须统一成 {name}（发现尖括号：%s）"
            % ", ".join("<%s>" % item for item in legacy)
        )
    for name in VAR_RE.findall(text):
        if name not in COMMAND_VARS:
            problems.append("未知占位符 {%s}（允许：%s）"
                            % (name, ", ".join(COMMAND_VARS)))
    return problems
