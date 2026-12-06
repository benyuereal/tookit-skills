#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from . import command as CMD
from . import producers as PROD
from . import task_registry as TR
from .contracts import ArtifactKind

MAX_PROMPT_LINES = 100
MAX_CARD_LINES = 40
MAX_GLOBAL_LINES = 20
MAX_STATE_LINES = 40

PROMPTS_ROOT = TR.REPO_ROOT / "Plugins" / "ops" / "prompts"
DEFAULT_GLOBAL_PATH = PROMPTS_ROOT / "global.md"
STATES_ROOT = PROMPTS_ROOT / "states"
TASKS_ROOT = PROMPTS_ROOT / "tasks"

PROMPT_KEYS: tuple[str, ...] = tuple(TR.PROMPT_KEYS)

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "2>/dev/null",
    "OPS_GATE_PERF_EVIDENCE=off",
    "绕门",
    "绕过门",
    "绕过 gate",
    "跳过 gate",
    "忽略门禁",
)

_VAR_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")

_MAX_PROBLEMS = 3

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

def _kind(raw: Any) -> str:
    return _value(raw).lower()

def _as_object(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SimpleNamespace(**{_value(key): _as_object(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_as_object(item) for item in value]
    return value

def _items(raw: Any) -> list[Any]:
    if not raw:
        return []
    return list(raw)

def prompt_key(bb: Any) -> str:
    return TR.prompt_key(_as_object(bb))

def _read_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError("prompt 文件缺失：%s" % path) from exc
    return [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]

def _compact_lines(lines: list[str], max_lines: int) -> list[str]:
    compact: list[str] = []
    for line in lines:
        line = line.rstrip()
        if not line:
            if not compact or compact[-1] == "":
                continue
        compact.append(line)
    while compact and compact[-1] == "":
        compact.pop()
    if len(compact) > max_lines:
        compact = compact[: max_lines - 1]
        compact.append("…（超过 %d 行上限，已截断；完整内容见源文件）" % max_lines)
    return compact

def _load_prompt_file(path: Path, *, max_lines: int, what: str) -> list[str]:
    try:
        return _compact_lines(_read_lines(Path(path)), max_lines)
    except FileNotFoundError as exc:
        raise FileNotFoundError("%s 缺失：%s" % (what, path)) from exc

def _evidence_kinds(bb: Any) -> set[str]:
    evidence = _field(bb, "evidence", None)
    if not isinstance(evidence, Mapping):
        return set()
    kinds: set[str] = set()
    for key, ref in evidence.items():
        kind = _kind(key) or _kind(_field(ref, "kind", ""))
        if kind:
            kinds.add(kind)
    return kinds

def _upstream_kinds(task_spec: Any) -> list[str]:
    return [_kind(item) for item in _items(_field(task_spec, "upstream", ()))]

def _external_inputs(task_spec: Any) -> list[str]:
    return [
        _value(item)
        for item in _items(_field(task_spec, "external_inputs", ()))
        if _value(item)
    ]

def _downstream_kinds(task_spec: Any) -> list[str]:
    return [_kind(item) for item in _items(_field(task_spec, "downstream", ()))]

def _tool_bindings(task_spec: Any) -> list[Any]:
    return _items(_field(task_spec, "tools", ()))

def _tool_names(task_spec: Any, *, required: bool) -> list[str]:
    names: list[str] = []
    for binding in _tool_bindings(task_spec):
        if bool(_field(binding, "required", True)) != required:
            continue
        name = _value(_field(binding, "tool", ""))
        if name:
            names.append(name)
    return names

def _producer_tool(task_spec: Any, kind: str) -> str:
    for binding in _tool_bindings(task_spec):
        if _kind(_field(binding, "collects", "")) == kind:
            return _value(_field(binding, "tool", ""))
    return ""

def _blocked_problems(bb: Any) -> list[dict[str, str]]:
    decision = _field(bb, "next_action", None)
    problems: list[dict[str, str]] = []
    for item in _items(_field(decision, "blocked", None)):
        rule_id = _value(_field(item, "rule_id", ""))
        if not rule_id:
            continue
        problems.append(
            {
                "rule_id": rule_id,
                "threshold": _value(_field(item, "threshold", "")),
                "current": _value(_field(item, "current", "")),
                "how_to_satisfy": _value(_field(item, "how_to_satisfy", "")),
                "retry_hint": _value(_field(item, "retry_hint", "")),
            }
        )
    return problems

def _blocked_rule_ids(bb: Any) -> set[str]:
    return {problem["rule_id"] for problem in _blocked_problems(bb)}

def _action_is_blocked(bb: Any) -> bool:
    action = _field(bb, "next_action", None)
    if _items(_field(action, "blocked", None)):
        return True
    return _value(_field(action, "kind", "")).lower() == "blocked"

def _command_vars(bb: Any, task_spec: Any) -> dict[str, str]:
    return CMD.command_vars(bb, task_spec)

def _render_command(command: str, bb: Any, task_spec: Any) -> str:
    text = _value(command)
    if not text:
        return "（TaskSpec.command 为空；用 `loop.py next --json` 取命令）"
    return CMD.render_command(text, bb, task_spec)

def _render_retry_hint(bb: Any, task_spec: Any) -> str:
    hint = _value(_field(_field(bb, "next_action", None), "retry_hint", ""))
    if hint:
        return hint
    fallback = _field(task_spec, "fallback", None)
    parts = ["可重试" if bool(_field(task_spec, "retryable", True)) else "不可重试"]
    retry_max = _field(fallback, "retry_max", None)
    if retry_max is not None:
        parts.append("retry_max=%s" % retry_max)
    if bool(_field(fallback, "mark_refuted", False)):
        parts.append("失败记 refuted")
    if bool(_field(fallback, "stop", False)):
        parts.append("失败即判停")
    parts.append("被拒先解 rule_id，不要换方向")
    return "；".join(parts)

def _render_command(command: str, bb: Any, task_spec: Any) -> str:
    return CMD.render_command(command, bb, task_spec)

def _fit_card(lines: list[str]) -> list[str]:
    if len(lines) <= MAX_CARD_LINES:
        return lines
    fitted = lines[: MAX_CARD_LINES - 1]
    fitted.append("…（任务卡超过 %d 行上限，已截断）" % MAX_CARD_LINES)
    return fitted

def render_task_card(bb: Any, task_spec: Any) -> str:
    task = _value(_field(task_spec, "task_type", ""))
    phase = _value(_field(task_spec, "phase", ""))
    purpose = _value(_field(task_spec, "purpose", ""))
    upstream = _upstream_kinds(task_spec)
    external = _external_inputs(task_spec)
    downstream = _downstream_kinds(task_spec)
    evidence = _evidence_kinds(bb)

    lines = ["### 本步任务：%s（phase=%s）" % (task, phase)]
    if purpose:
        lines.append("目标：%s" % purpose)

    blocked_rules = _blocked_rule_ids(bb)

    has_decision = _field(bb, "next_action", None) is not None

    def _upstream_gap(kind: str) -> bool:
        if kind in evidence:
            return False
        artifact = ArtifactKind.parse(kind)
        if PROD.is_external(artifact):
            return False
        if has_decision:
            predicate = PROD.ARTIFACT_PREDICATE.get(artifact)
            if predicate is not None and ("upstream." + predicate) not in blocked_rules:
                return False
            return True
        return True

    if upstream:
        marks = [
            "%s %s" % (kind, "❌" if _upstream_gap(kind) else "✅")
            for kind in upstream
        ]
        lines.append("上游：%s" % "  ".join(marks))
    elif external:
        lines.append("上游：（无 artifact；外部输入：%s）" % ", ".join(external))
    for kind in upstream:
        if not _upstream_gap(kind):
            continue
        producer = _producer_tool(task_spec, kind)
        how = (
            "用 `%s` 产出 %s" % (producer, kind)
            if producer
            else "补齐 %s 证据（生产者见 pipeline.producers）" % kind
        )
        lines.append(
            "  缺口：%s（rule_id=upstream.%s；how_to_satisfy：%s）"
            % (kind, PROD.ARTIFACT_PREDICATE.get(ArtifactKind.parse(kind), "?"), how)
        )

    if downstream:
        lines.append("下游（完成判据）：%s" % " + ".join(downstream))

    required = _tool_names(task_spec, required=True)
    optional = _tool_names(task_spec, required=False)
    tool_line = "工具（required）：%s" % (", ".join(required) or "无")
    if optional:
        tool_line += "；optional：%s" % ", ".join(optional)
    lines.append(tool_line)

    gate = _value(_field(task_spec, "gate", ""))
    hooks = [_value(hook) for hook in _items(_field(task_spec, "hook_gates", ()))]
    gate_line = "gate：%s" % (gate or "（未声明）")
    if hooks:
        gate_line += "（hook：%s）" % ", ".join(hooks)
    lines.append(gate_line)

    problems = _blocked_problems(bb)
    if problems:
        lines.append(
            "gate 阈值（本轮 blocked %d 条，按 threshold/current 对齐）" % len(problems)
        )
        for problem in problems[:_MAX_PROBLEMS]:
            detail = ["rule_id=%s" % problem["rule_id"]]
            if problem["threshold"]:
                detail.append("threshold=%s" % problem["threshold"])
            if problem["current"]:
                detail.append("current=%s" % problem["current"])
            lines.append("- " + "；".join(detail))
            if problem["how_to_satisfy"]:
                lines.append("  how_to_satisfy：%s" % problem["how_to_satisfy"])
            if problem["retry_hint"]:
                lines.append("  retry_hint：%s" % problem["retry_hint"])
        if len(problems) > _MAX_PROBLEMS:
            lines.append("…（另有 %d 条，见 `loop.py next --json`）" % (len(problems) - _MAX_PROBLEMS))
    elif _action_is_blocked(bb):
        lines.append("阻塞：next_action 标 blocked 但没有明细（见 `loop.py next --json` 的 reason）")
    else:
        lines.append("gate 阈值：无 blocked 时以 gate 判定为准；判据从 `loop.py next --json` 读")

    lines.append("命令：%s" % _render_command(_value(_field(task_spec, "command", "")), bb, task_spec))
    lines.append("重试：%s" % _render_retry_hint(bb, task_spec))
    return "\n".join(_fit_card(lines))

def _instrument_lines(task_spec: Any) -> list[str]:
    instrument = _field(task_spec, "instrument", None)
    if instrument is None:
        addendum = _value(_field(task_spec, "prompt_addendum", "")) or (
            "prompts/tasks/%s.md" % _value(_field(task_spec, "task_type", ""))
        )
        return ["instrument：未由 loader 注入；动作片段见 %s" % addendum]

    lines: list[str] = []
    objective = _value(_field(instrument, "objective", ""))
    if objective:
        lines.append("objective：%s" % objective)
    steps = [_value(item) for item in _items(_field(instrument, "steps", ())) if _value(item)]
    if steps:
        lines.append("steps：")
        lines.extend("%d. %s" % (index + 1, step) for index, step in enumerate(steps))
    for label, name in (("acceptance", "acceptance"), ("prohibited", "prohibited")):
        values = [_value(item) for item in _items(_field(instrument, name, ())) if _value(item)]
        if values:
            lines.append("%s：%s" % (label, "；".join(values)))
    output_contract = _value(_field(instrument, "output_contract", ""))
    if output_contract:
        lines.append("output_contract：%s" % output_contract)
    return lines

def _assemble(blocks: list[list[str]], limit: int, *, trimmable: tuple[int, ...]) -> str:
    total = sum(len(block) for block in blocks) + (len(blocks) - 1)
    if total <= limit:
        return "\n\n".join("\n".join(block) for block in blocks)

    trimmed = False
    for index in trimmable:
        if index >= len(blocks):
            continue
        block = blocks[index]
        while total > limit and len(block) > 1:
            block.pop()
            total -= 1
            trimmed = True
        if total <= limit:
            break
    if total > limit:
        raise ValueError(
            "prompt 超长：%d 行 > %d 行上限（global/instrument/card 已占满）" % (total, limit)
        )
    if trimmed:
        for index in trimmable:
            if index < len(blocks) and len(blocks[index]) > 1:
                blocks[index][-1] = "…（按 ≤%d 行预算截断）" % limit
                break
    return "\n\n".join("\n".join(block) for block in blocks)

def render_prompt(
    bb: Any,
    task_spec: Any,
    *,
    global_path: str | Path | None = None,
    include_instrument: bool = True,
    prompts_root: str | Path | None = None,
) -> str:
    root = Path(prompts_root) if prompts_root is not None else PROMPTS_ROOT
    state_key = prompt_key(bb)
    global_file = Path(global_path) if global_path is not None else root / "global.md"
    global_lines = _load_prompt_file(global_file, max_lines=MAX_GLOBAL_LINES, what="全局硬规则")
    state_lines = _load_prompt_file(
        root / "states" / ("%s.md" % state_key),
        max_lines=MAX_STATE_LINES,
        what="状态模板",
    )

    task = _value(_field(task_spec, "task_type", ""))
    phase = _value(_field(task_spec, "phase", ""))
    blocks: list[list[str]] = [
        [
            "# 算子优化执行 prompt（task=%s · phase=%s · prompt_key=%s）"
            % (task, phase, state_key)
        ],
        ["## 1. 全局硬规则"] + global_lines,
        ["## 2. 状态：%s" % state_key] + state_lines,
    ]
    if include_instrument:
        blocks.append(
            ["## 3. 本步任务：%s（phase=%s）" % (task, phase)] + _instrument_lines(task_spec)
        )
    card_lines = render_task_card(bb, task_spec).split("\n")
    blocks.append(["## 4. 任务卡（Blackboard × TaskSpec 自动渲染）"] + card_lines)
    trimmable = (2, 3) if include_instrument else (2,)
    return _assemble(blocks, MAX_PROMPT_LINES, trimmable=trimmable)

__all__ = [
    "DEFAULT_GLOBAL_PATH",
    "FORBIDDEN_TOKENS",
    "MAX_CARD_LINES",
    "MAX_GLOBAL_LINES",
    "MAX_PROMPT_LINES",
    "MAX_STATE_LINES",
    "PROMPT_KEYS",
    "PROMPTS_ROOT",
    "STATES_ROOT",
    "TASKS_ROOT",
    "prompt_key",
    "render_prompt",
    "render_task_card",
]
