#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import contracts as C
from . import decision as D
from . import executor as EX
from . import rules

__all__ = [
    "POLICY_ID",
    "MAX_PROMPT_LINES",
    "ComposeProblem",
    "ComposeResult",
    "plan_next",
]

POLICY_ID = "P5-F/compose-v0"

MAX_PROMPT_LINES = 100

RULE_PROMPT_MISSING = "compose.prompt.missing"

@dataclass(frozen=True)
class _DecisionActionView:

    action: C.Action
    retry_hint: str = ""
    reasons: tuple[str, ...] = ()

    @property
    def kind(self) -> str:
        return self.action.kind.value

    @property
    def task_type(self) -> str:
        return self.action.task_type

    @property
    def blocked(self) -> tuple[C.GateProblem, ...]:
        return self.action.blocked

    @property
    def command(self) -> str:
        return self.action.command

    @classmethod
    def of(cls, decision: D.Decision) -> "_DecisionActionView":
        return cls(
            action=decision.to_action(),
            retry_hint=str(getattr(decision, "retry_hint", "") or ""),
            reasons=tuple(getattr(decision, "reasons", ()) or ()),
        )

class _DecisionBlackboard(Mapping):

    def __init__(self, bb: Any, decision: D.Decision) -> None:
        self._bb = bb
        self._next = _DecisionActionView.of(decision)
        try:
            self._keys = tuple(field.name for field in dataclasses.fields(bb))
        except TypeError:  # pragma: no cover - Blackboard 之外的对象由 decision 层先拒
            raise TypeError(
                "plan_next(bb) 需要 pipeline.blackboard.Blackboard，实际 %s"
                % type(bb).__name__
            ) from None

    def __getitem__(self, key: str) -> Any:
        if key == "next_action":
            return self._next
        try:
            return getattr(self._bb, key)
        except AttributeError:
            raise KeyError(key) from None

    def __iter__(self):
        keys = self._keys
        if "next_action" not in keys:
            keys = keys + ("next_action",)
        return iter(keys)

    def __len__(self) -> int:
        return len(self._keys) + (0 if "next_action" in self._keys else 1)

@dataclass(frozen=True)
class ComposeProblem(C.GateProblem):

    source: str = "compose"

def _problem_dict(source: str, problem: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"source": source}
    row.update(problem.to_dict())
    return row

def _spec_summary(spec: Any) -> dict[str, Any] | None:
    if spec is None:
        return None
    task_type = getattr(spec, "task_type", "")
    phase = getattr(spec, "phase", "")
    executor = getattr(spec, "executor", "")
    return {
        "task_type": str(getattr(task_type, "value", task_type) or ""),
        "phase": str(getattr(phase, "value", phase) or ""),
        "executor": str(getattr(executor, "value", executor) or ""),
        "gate": str(getattr(spec, "gate", "") or ""),
        "command": str(getattr(spec, "command", "") or ""),
        "upstream": [str(getattr(kind, "value", kind)) for kind in (getattr(spec, "upstream", ()) or ())],
        "external_inputs": [
            str(item) for item in (getattr(spec, "external_inputs", ()) or ())
        ],
        "downstream": [
            str(getattr(kind, "value", kind)) for kind in (getattr(spec, "downstream", ()) or ())
        ],
        "has_instrument": getattr(spec, "instrument", None) is not None,
    }

@dataclass(frozen=True)
class ComposeResult:

    signature: D.StateSignature
    decision: D.Decision
    execution: EX.ExecutionPlan
    task_spec: Any
    prompt: str
    prompt_key: str = "unknown"
    prompt_source: str = ""
    render_error: str = ""
    notes: tuple[str, ...] = ()
    problems: tuple[ComposeProblem, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str):
            object.__setattr__(self, "prompt", "" if self.prompt is None else str(self.prompt))
        object.__setattr__(self, "notes", tuple(self.notes or ()))
        object.__setattr__(self, "problems", tuple(self.problems or ()))

    @property
    def task_type(self) -> str:
        return str(getattr(self.decision, "task_type", "") or "")

    @property
    def kind(self) -> str:
        return str(getattr(self.execution, "kind", "") or "")

    @property
    def executable(self) -> bool:
        return not self.blocked

    @property
    def blocked(self) -> tuple[dict[str, Any], ...]:
        rows: list[dict[str, Any]] = []
        for source, problems in (
            ("decision", getattr(self.decision, "blocked", ()) or ()),
            ("execution", getattr(self.execution, "blocked", ()) or ()),
            ("compose", self.problems),
        ):
            for problem in problems:
                rows.append(_problem_dict(source, problem))
        return tuple(rows)

    @property
    def blocked_rule_ids(self) -> tuple[str, ...]:
        return tuple(row["rule_id"] for row in self.blocked)

    @property
    def prompt_lines(self) -> int:
        return len(self.prompt.splitlines()) if self.prompt else 0

    def to_json(self) -> dict[str, Any]:
        prompt = self.prompt or ""
        signature = getattr(self.signature, "to_dict", None)
        decision = getattr(self.decision, "to_json", None)
        execution = getattr(self.execution, "to_json", None)
        return {
            "policy_id": POLICY_ID,
            "signature": signature() if callable(signature) else {},
            "decision": decision() if callable(decision) else {},
            "execution": execution() if callable(execution) else {},
            "task_spec": _spec_summary(self.task_spec),
            "prompt": {
                "key": self.prompt_key,
                "source": self.prompt_source,
                "available": bool(prompt.strip()),
                "lines": self.prompt_lines,
                "chars": len(prompt),
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else "",
            },
            "blocked": list(self.blocked),
            "executable": self.executable,
            "notes": list(self.notes),
            "render_error": self.render_error,
        }

def _load_tasks() -> tuple[Any, Any, str]:
    try:
        from . import task_registry as TR

        return TR.TASKS, TR, ""
    except Exception as exc:  # noqa: BLE001 - 注册表坏掉只降级，不能让 compose 不可用
        return None, None, "task_registry_unavailable: %s: %s" % (
            type(exc).__name__,
            exc,
        )

def _load_render() -> Any:
    try:
        from . import render as R

        return R
    except Exception:  # noqa: BLE001 - render 是可选渲染器；缺了只降级 prompt
        return None

def _task_key(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()

def _lookup_spec(tasks: Any, task_type: str) -> Any:
    if tasks is None:
        return None
    spec_for = getattr(tasks, "spec_for", None)
    if callable(spec_for):
        try:
            return spec_for(task_type)
        except Exception:  # noqa: BLE001 - 未知 task/加载失败都退兜底
            return None
    if isinstance(tasks, Mapping):
        for key, value in tasks.items():
            if _task_key(key) == task_type:
                return value
        return None
    for spec in tasks:
        if _task_key(getattr(spec, "task_type", "")) == task_type:
            return spec
    return None

def _resolve_spec(decision: D.Decision, tasks: Any) -> tuple[Any, list[str]]:
    notes: list[str] = []
    task_type = str(getattr(decision, "task_type", "") or "")
    spec = _lookup_spec(tasks, task_type)
    if spec is None:
        notes.append(
            "task_spec_fallback: 注册表里没有 task=%s 的 TaskSpec，用 Decision.task 兜底"
            "（缺 tools/instrument/executor，执行计划可能降级）" % task_type
        )
        spec = getattr(decision, "task", None)
    elif getattr(spec, "instrument", None) is None:
        notes.append(
            "instrument_missing: task=%s 的 prompt/instrument 未由 loader 注入"
            "（prompt 第 3 层降级为指针）" % task_type
        )
    upstream = tuple(getattr(spec, "upstream", ()) or ())
    downstream = tuple(getattr(spec, "downstream", ()) or ())
    overlap = [kind for kind in upstream if kind in downstream]
    if overlap:
        notes.append(
            "upstream_overlap=%s:%s（同一 artifact 既入口又出口：修复/审计类语义；"
            "组合层只记录不修复；FIX1 已把 card 的入口材料移到 external_inputs"
            "（task.md/reference），FIX4 的 producers.EXTERNAL_INPUTS 也登记了 SPEC）"
            % (task_type, ",".join(_task_key(kind) for kind in overlap))
        )
    return spec, notes

def _card_renderer(render_module: Any) -> Callable[[Any, Any], str] | None:
    renderer = getattr(render_module, "render_task_card", None)
    if not callable(renderer):
        return None

    def _render(bb: Any, task_spec: Any) -> str:
        try:
            return renderer(bb, task_spec)
        except Exception as exc:  # noqa: BLE001 - 渲染失败让 executor 走 instrument 回退
            raise _RenderFallback("card_render_failed: %s" % exc) from exc

    return _render

class _RenderFallback(RuntimeError):
    pass

def _render_prompt(
    view: Any,
    spec: Any,
    renderer: Any,
    render_module: Any,
) -> tuple[str, str, str, str]:
    key = "unknown"
    if render_module is not None:
        try:
            key = render_module.prompt_key(view)
        except Exception:  # noqa: BLE001 - prompt_key 只是状态标签，失败不影响主链
            key = "unknown"
    if renderer is not None:
        source = "injected"
        call: Callable[[Any, Any], str] = renderer
    elif render_module is not None:
        source = "pipeline.render.render_prompt"
        call = render_module.render_prompt
    else:
        return "", key, "", "render_unavailable: 未注入 renderer 且 render 模块不可用"

    try:
        prompt = call(view, spec)
    except FileNotFoundError as exc:
        return "", key, source, "prompt_file_missing: %s" % exc
    except Exception as exc:  # noqa: BLE001 - 任何渲染失败都降级，不抛（要求：缺文件不抛）
        return "", key, source, "%s: %s" % (type(exc).__name__, exc)
    if not isinstance(prompt, str):
        return "", key, source, "renderer_returned_%s_not_str" % type(prompt).__name__
    return prompt, key, source, ""

def plan_next(
    bb: Any,
    *,
    tasks: Any = None,
    renderer: Callable[[Any, Any], str] | None = None,
    card_renderer: Callable[[Any, Any], str] | None = None,
    tools: Any = None,
    stop_policy: Callable[[Any], Any] | None = None,
) -> ComposeResult:
    if bb is None:
        raise TypeError("plan_next(bb) 需要 Blackboard，实际 None")
    notes: list[str] = []

    sig = D.signature(bb)

    tasks_mapping = tasks
    render_module = _load_render()
    if tasks_mapping is None:
        tasks_mapping, _tr_module, registry_note = _load_tasks()
        if registry_note:
            notes.append(registry_note)

    decision = D.next_task(bb, tasks=tasks_mapping, stop_policy=stop_policy)

    spec, spec_notes = _resolve_spec(decision, tasks_mapping)
    notes.extend(spec_notes)

    view = _DecisionBlackboard(bb, decision)

    card = card_renderer if card_renderer is not None else _card_renderer(render_module)
    try:
        execution = EX.plan_execution(
            view, spec, renderer=card, tasks=tasks_mapping, tools=tools, signature=sig
        )
    except EX.ExecutorError as exc:
        if card is None:
            raise
        notes.append("card_renderer_fallback: %s" % exc)
        execution = EX.plan_execution(
            view, spec, renderer=None, tasks=tasks_mapping, tools=tools, signature=sig
        )

    prompt, prompt_key, prompt_source, render_error = _render_prompt(
        view, spec, renderer, render_module
    )
    if render_error:
        notes.append("prompt_unavailable: %s" % render_error)

    problems: list[ComposeProblem] = []
    if not prompt.strip() and getattr(execution, "kind", "") == EX.KIND_AGENT:
        data = rules.defaults(RULE_PROMPT_MISSING)
        problems.append(
            ComposeProblem(
                **data,
                rule_id=RULE_PROMPT_MISSING,
                message="executor=agent 但整轮 prompt 为空（缺模板或渲染失败）",
                current="empty",
            )
        )
        notes.append("blocked_by_compose=%s" % RULE_PROMPT_MISSING)

    notes.append("shadow_only: 组合层不执行、不写盘（P5-F 验收口径）")
    return ComposeResult(
        signature=sig,
        decision=decision,
        execution=execution,
        task_spec=spec,
        prompt=prompt,
        prompt_key=prompt_key,
        prompt_source=prompt_source,
        render_error=render_error,
        notes=tuple(dict.fromkeys(notes)),
        problems=tuple(problems),
    )
