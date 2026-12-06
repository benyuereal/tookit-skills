#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""命令模板渲染（FIX4 P1-1）：12 个 task 的 command **唯一**渲染口径。

## 修的是什么（R1 P0-4 / T3）

R1 实测同一任务三处渲染结果不一致：

- P5-A 的 12 条 command 模板全用**尖括号**（``<card>``×9、``<tag>``×3 …）；
- ``decision._render_command`` 只替换 ``{card}``/``{task}`` → 尖括号原样保留；
- ``render._render_command`` 替换 ``<card>`` 且换成**卡名**（``op-moe-layer-l1``），
  而 decision 换成**绝对路径** → 同一任务两份命令；
- ``<tag>`` 在 render 里被替成 ``best.tag``（历史冠军），不是本轮待测 tag。

现在统一到本模块：

1. **占位符语法 = ``{name}``**（单花括号；与 playbook 的 ``{{name}}`` 区分 ——
   playbook 那层是 shell 转义，最终进 task 的模板已经是单括号）；
2. **card = 绝对路径**（``bb.spec.path``；没有则保留 ``{card}``，不猜卡名）；
3. 只替换**已知且非空**的变量；未知 ``{x}`` **原样保留**（由执行/调用方填，
   ``Decision`` 不假装已渲染）；
4. decision / render / executor 三处都调 :func:`render_command`，结果逐字节一致。

变量清单（T3 断言只允许这些）：

================  =============================================
变量               来源
================  =============================================
``{card}``         Blackboard.spec.path（绝对路径）
``{shape}``        Blackboard.spec.shapes[0]
``{task}``         当前 TaskSpec.task_type
``{phase}``        当前 TaskSpec.phase
``{tag}``          本 task 的待测 tag（**不**拿历史冠军顶；缺省保留占位）
``{model}``        roofline model 名（卡参数，缺省保留占位）
``{control}`` / ``{candidate}`` / ``{champion}`` / ``{changes}``
                   配对/消融参数（运行期才知道，保留占位）
================  =============================================
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: 仓库根（``Plugins/ops/pipeline/command.py`` → 上三级）；用于把仓库相对卡路径
#: 渲染成绝对路径（R1 P0-4：card 变量统一绝对路径，跨 cwd 也能执行）。
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _abs_path(raw: str) -> str:
    """仓库相对路径 → 绝对路径；绝对路径/空串原样返回。"""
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

#: ``{name}`` 占位符（只认小写 snake_case，避免误伤 shell 的 ``${x}`` 之外语法）。
VAR_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")

#: 12 条 command 允许出现的占位符（**唯一清单**；T3 断言不许出现清单外的）。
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

#: 运行时才知道、渲染时保留占位的变量（executor 的 notes 会列出来）。
RUNTIME_VARS: frozenset[str] = frozenset(
    {"tag", "model", "control", "candidate", "champion", "changes"}
)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """按名字取字段（dataclass 属性或 Mapping 键都支持；与 render 同口径）。"""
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
    """命令模板可用的变量（已知且非空的才会被替换；其余保持空串 → 保留占位）。"""
    card_spec = _field(bb, "spec", None)
    shapes = _field(card_spec, "shapes", ()) or ()
    shape = _value(shapes[0]) if isinstance(shapes, (list, tuple)) and shapes else ""
    task_type = _value(_field(task_spec, "task_type", ""))
    phase = _value(_field(task_spec, "phase", ""))
    return {
        # card 统一为**绝对路径**（R1 P0-4：decision 与 render 不许一个卡名一个路径）
        "card": _abs_path(_value(_field(card_spec, "path", ""))),
        "shape": shape,
        "task": task_type,
        "phase": phase,
        # 以下运行期变量：本层不知道，保留占位（不拿 best.tag 顶）
        "tag": _value(_field(bb, "tag", "")),
        "model": _value(_field(card_spec, "model", "")),
        "control": _value(_field(bb, "control", "")),
        "candidate": _value(_field(bb, "candidate", "")),
        "champion": _value(_field(bb, "champion", "")),
        "changes": _value(_field(bb, "changes", "")),
    }


def render_command(template: Any, bb: Any = None, task_spec: Any = None) -> str:
    """渲染命令模板：只替换已知且非空变量，未知/空变量保留 ``{x}`` 占位。

    纯函数：不读文件、不 print、不执行；decision/render/executor 共用。
    """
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
    """命令里仍未渲染的 ``{x}`` 占位（按首次出现顺序；含清单外变量，便于发现 typo）。"""
    found: list[str] = []
    for match in VAR_RE.finditer(str(command or "")):
        token = "{%s}" % match.group(1)
        if token not in found:
            found.append(token)
    return tuple(found)


def validate_template(template: str) -> list[str]:
    """校验一条 command 模板（T3 的静态判据；不执行命令）。

    - 占位符必须在 :data:`COMMAND_VARS` 里（防 ``{tags}`` 这类 typo 静默留下）；
    - 占位符必须是单花括号 ``{x}``（不许 ``<x>`` —— R1 的混用源头）；
    - 模板不能为空、不能多行。
    """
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
