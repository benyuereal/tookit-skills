#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import command as CMD
from . import contracts as C
from . import producers as PROD
from . import rules

__all__ = [
    "POLICY_ID",
    "KIND_AGENT",
    "KIND_MCP",
    "KIND_AUTO",
    "EXECUTION_KINDS",
    "DEFAULT_EXECUTOR_BY_TASK",
    "ARGS_TEMPLATES",
    "DEFAULT_TOOL_ARGS",
    "ExecutorError",
    "GateProblem",
    "PlannedTool",
    "ExecutionPlan",
    "ExecutionResult",
    "Executor",
    "plan_execution",
    "record_result",
    "resolve_executor_mode",
    "evidence_kind",
    "evidence_of",
]

POLICY_ID = "P5-E/executor-v0"

KIND_AGENT = "agent"      # prompt + command 交给 agent 执行（写实现/改 candidates）
KIND_MCP = "mcp"          # 经 MCP 工具执行（isa_probe / distill_knowledge）
KIND_AUTO = "auto"        # 由调用方跑 command（脚本/CLI 动作，如 loop.py run）

EXECUTION_KINDS: tuple[str, ...] = (KIND_AGENT, KIND_MCP, KIND_AUTO)

DEFAULT_EXECUTOR_BY_TASK: dict[str, str] = {
    "card": KIND_AUTO,
    "analyze": KIND_AUTO,
    "direction": KIND_AGENT,
    "implement": KIND_AGENT,
    "ab_test": KIND_AUTO,
    "ablate": KIND_AUTO,
    "isa": KIND_MCP,
    "paired": KIND_AUTO,
    "claim": KIND_AUTO,
    "promote": KIND_AUTO,
    "deliver": KIND_AUTO,
    "sediment": KIND_MCP,
}

ARGS_TEMPLATES: dict[str, dict[str, Any]] = {
    "isa_probe": {
        "so_path": "<build>/ship.so",
        "kernel": "<kernel>",
        "expect": "<isa_expect>",
    },
    "distill_knowledge": {"card": "<card>"},
}
DEFAULT_TOOL_ARGS: dict[str, Any] = {"card": "<card>"}

_PLACEHOLDER_RE = re.compile(r"<([A-Za-z_][\w.-]*)>|\{([A-Za-z_][\w.]*)\}")

_ARTIFACT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ID_RE = _ARTIFACT_KEY_RE

_KIND_RE = re.compile(r"^[a-z]+$")

class ExecutorError(ValueError):
    pass

def _text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ExecutorError("期望 str，收到 %r（类型 %s）" % (value, type(value).__name__))
    return value.strip()

def _enum_value(raw: Any) -> Any:
    return getattr(raw, "value", raw)

def evidence_kind(raw: Any) -> str:
    value = _enum_value(raw)
    if not isinstance(value, str):
        raise ExecutorError("artifact kind 必须是 ArtifactKind 或 str，收到 %r" % (raw,))
    value = value.strip()
    if not value:
        raise ExecutorError("artifact kind 不能为空")
    if not _ARTIFACT_KEY_RE.match(value):
        raise ExecutorError("artifact kind 非法（要小写 snake_case）：%r" % value)
    return value

def _kind_list(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, C.ArtifactKind)):
        return (evidence_kind(raw),)
    if not isinstance(raw, Iterable):
        raise ExecutorError("%s 必须是可迭代的 ArtifactKind 序列，收到 %r" % (where, raw))
    return tuple(evidence_kind(item) for item in raw)

def _str_tuple(raw: Any, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,) if raw.strip() else ()
    if not isinstance(raw, Iterable):
        raise ExecutorError("%s 必须是 str 序列，收到 %r" % (where, raw))
    out: list[str] = []
    for item in raw:
        value = _text(item)
        if value:
            out.append(value)
    return tuple(out)

def evidence_of(bb: Any) -> dict[str, Any]:
    if bb is None:
        return {}
    if isinstance(bb, Mapping):
        raw = bb.get("evidence", bb)
    else:
        raw = getattr(bb, "evidence", None)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ExecutorError(
            "bb.evidence 必须是 Mapping[ArtifactKind, ArtifactRef]，收到 %s"
            % type(raw).__name__
        )
    return {evidence_kind(key): ref for key, ref in raw.items() if ref is not None}

def _coerce_kind(raw: Any, where: str = "executor") -> str:
    value = _enum_value(raw)
    if not isinstance(value, str):
        raise ExecutorError("%s 必须是 str/枚举，收到 %r" % (where, raw))
    value = value.strip().lower()
    if not _KIND_RE.match(value):
        raise ExecutorError("%s 格式非法：%r" % (where, raw))
    if value not in EXECUTION_KINDS:
        raise ExecutorError(
            "%s=%r 未知（只允许 %s）" % (where, raw, "/".join(EXECUTION_KINDS))
        )
    return value

def _task_type_of(task_spec: Any) -> str:
    value = _enum_value(getattr(task_spec, "task_type", ""))
    if not isinstance(value, str):
        raise ExecutorError("task_spec.task_type 必须是 str/TaskType，收到 %r" % (value,))
    value = value.strip().lower()
    if not value:
        raise ExecutorError("task_spec.task_type 不能为空")
    return value

def resolve_executor_mode(task_spec: Any) -> str:
    if task_spec is None:
        raise ExecutorError("task_spec 不能为空")
    raw = getattr(task_spec, "executor", None)
    if raw is not None:
        return _coerce_kind(raw, "TaskSpec.executor")
    task_type = _task_type_of(task_spec)
    if task_type in DEFAULT_EXECUTOR_BY_TASK:
        return DEFAULT_EXECUTOR_BY_TASK[task_type]
    if _text(getattr(task_spec, "command", "")):
        return KIND_AUTO
    if tuple(getattr(task_spec, "tools", ()) or ()):
        return KIND_MCP
    return KIND_AGENT

GateProblem = C.GateProblem

@dataclass(frozen=True)
class PlannedTool:

    tool: str
    mcp_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    collects: str = ""
    required: bool = True

    @property
    def id(self) -> str:
        return self.tool

    def to_json(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "mcp_name": self.mcp_name,
            "args": dict(self.args),
            "collects": self.collects,
            "required": self.required,
        }

@dataclass(frozen=True)
class ExecutionPlan:

    kind: str
    task_type: str = ""
    phase: str = ""
    gate: str = ""
    hook_gates: tuple[str, ...] = ()
    prompt: str = ""
    command: str = ""
    tool: PlannedTool | None = None
    expected_downstream: tuple[str, ...] = ()
    blocked: tuple[GateProblem, ...] = ()
    notes: tuple[str, ...] = ()
    retryable: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _coerce_kind(self.kind, "ExecutionPlan.kind"))
        object.__setattr__(self, "hook_gates", _str_tuple(self.hook_gates, "ExecutionPlan.hook_gates"))
        object.__setattr__(
            self, "expected_downstream",
            _kind_list(self.expected_downstream, "ExecutionPlan.expected_downstream"),
        )
        object.__setattr__(self, "blocked", tuple(self.blocked))
        for problem in self.blocked:
            if not isinstance(problem, GateProblem):
                raise ExecutorError("ExecutionPlan.blocked 必须是 GateProblem 序列")
        object.__setattr__(self, "notes", _str_tuple(self.notes, "ExecutionPlan.notes"))
        if not isinstance(self.tool, (PlannedTool, type(None))):
            raise ExecutorError("ExecutionPlan.tool 必须是 PlannedTool 或 None")
        if not isinstance(self.retryable, bool):
            raise ExecutorError("ExecutionPlan.retryable 必须是布尔")

    @property
    def executable(self) -> bool:
        return not self.blocked

    def to_json(self) -> dict[str, Any]:
        return {
            "policy_id": POLICY_ID,
            "kind": self.kind,
            "task_type": self.task_type,
            "phase": self.phase,
            "gate": self.gate,
            "hook_gates": list(self.hook_gates),
            "prompt": self.prompt,
            "command": self.command,
            "tool": self.tool.to_json() if self.tool is not None else None,
            "expected_downstream": list(self.expected_downstream),
            "blocked": [problem.to_dict() for problem in self.blocked],
            "executable": self.executable,
            "retryable": self.retryable,
            "notes": list(self.notes),
        }

@dataclass(frozen=True)
class ExecutionResult:

    kind: str
    ok: bool
    produced: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    blocked: tuple[GateProblem, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _coerce_kind(self.kind, "ExecutionResult.kind"))
        object.__setattr__(self, "produced", _kind_list(self.produced, "ExecutionResult.produced"))
        object.__setattr__(self, "missing", _kind_list(self.missing, "ExecutionResult.missing"))
        object.__setattr__(
            self, "unexpected", _kind_list(self.unexpected, "ExecutionResult.unexpected")
        )
        object.__setattr__(self, "blocked", tuple(self.blocked))
        object.__setattr__(self, "notes", _str_tuple(self.notes, "ExecutionResult.notes"))
        if not isinstance(self.ok, bool):
            raise ExecutorError("ExecutionResult.ok 必须是布尔")

    def to_json(self) -> dict[str, Any]:
        return {
            "policy_id": POLICY_ID,
            "kind": self.kind,
            "ok": self.ok,
            "produced": list(self.produced),
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "blocked": [problem.to_dict() for problem in self.blocked],
            "notes": list(self.notes),
        }

def _resolve_spec(task_spec: Any, tasks: Any) -> Any:
    if task_spec is None:
        raise ExecutorError("task_spec 不能为空")
    if hasattr(task_spec, "task_type"):
        return task_spec
    wanted = _enum_value(task_spec)
    if not isinstance(wanted, str):
        raise ExecutorError("task_spec 必须是 TaskSpec 或 task_type 字符串，收到 %r" % (task_spec,))
    wanted = wanted.strip().lower()
    found = _lookup_task(tasks, wanted)
    if found is None:
        raise ExecutorError(
            "tasks= 里找不到 task_type=%r 的 TaskSpec（注入 tasks= 或用 TaskSpec 对象）" % wanted
        )
    return found

def _lookup_task(tasks: Any, wanted: str) -> Any:
    if tasks is None:
        return None
    if isinstance(tasks, Mapping):
        for key, value in tasks.items():
            if _enum_value(key) == wanted:
                return value
            if getattr(value, "task_type", None) is not None and _task_type_of(value) == wanted:
                return value
        return None
    spec_for = getattr(tasks, "spec_for", None)
    if callable(spec_for):
        try:
            return spec_for(wanted)
        except Exception:  # noqa: BLE001 - 注入注册表的自定义异常统一转契约错误
            return None
    if isinstance(tasks, Iterable) and not isinstance(tasks, (str, bytes)):
        for value in tasks:
            if _task_type_of(value) == wanted:
                return value
    return None

def _instrument_of(task_spec: Any) -> Any:
    return getattr(task_spec, "instrument", None)

def _instrument_field(instrument: Any, name: str) -> Any:
    if instrument is None:
        return None
    if isinstance(instrument, Mapping):
        return instrument.get(name)
    return getattr(instrument, name, None)

def _instrument_list(instrument: Any, name: str) -> tuple[str, ...]:
    raw = _instrument_field(instrument, name)
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    if not isinstance(raw, Iterable):
        raise ExecutorError("instrument.%s 必须是 str 序列" % name)
    return tuple(str(item).strip() for item in raw if str(item).strip())

def _fallback_prompt(task_spec: Any) -> str:
    task_type = _task_type_of(task_spec)
    phase = _text(_enum_value(getattr(task_spec, "phase", "")))
    purpose = _text(getattr(task_spec, "purpose", ""))
    command = _text(getattr(task_spec, "command", ""))
    addendum = _text(getattr(task_spec, "prompt_addendum", ""))
    instrument = _instrument_of(task_spec)

    header = "## 本步任务：%s" % task_type
    if phase:
        header += "（phase=%s）" % phase
    lines: list[str] = [header]
    if purpose:
        lines.append("目的：%s" % purpose)

    if instrument is None:
        if not command:
            return ""
        lines.append("命令：%s" % command)
        lines.append("（instrument 未注入：完整 prompt 见 %s）" % (addendum or "prompts/tasks/<task>.md"))
        return "\n".join(lines)

    objective = _text(_instrument_field(instrument, "objective"))
    if objective:
        lines.append("目标：%s" % objective)
    steps = _instrument_list(instrument, "steps")
    if steps:
        lines.append("步骤：")
        lines.extend("%d. %s" % (index + 1, step) for index, step in enumerate(steps))
    acceptance = _instrument_list(instrument, "acceptance")
    if acceptance:
        lines.append("验收：")
        lines.extend("- %s" % item for item in acceptance)
    prohibited = _instrument_list(instrument, "prohibited")
    if prohibited:
        lines.append("禁止：")
        lines.extend("- %s" % item for item in prohibited)
    output_contract = _text(_instrument_field(instrument, "output_contract"))
    if output_contract:
        lines.append("输出契约：%s" % output_contract)
    if command:
        lines.append("命令：%s" % command)
    if addendum:
        lines.append("完整 prompt：%s" % addendum)
    return "\n".join(lines)

def _render(renderer: Any, bb: Any, task_spec: Any) -> str:
    try:
        rendered = renderer(bb, task_spec)
    except Exception as exc:  # noqa: BLE001 - renderer 失败必须显式，不许静默降级
        raise ExecutorError("renderer(bb, task_spec) 调用失败：%s" % exc) from exc
    if not isinstance(rendered, str):
        raise ExecutorError(
            "renderer 必须返回 str（收到 %s）" % type(rendered).__name__
        )
    return rendered

def _tool_index(tools: Any) -> dict[str, str]:
    index: dict[str, str] = {}
    if tools is None:
        return index
    if isinstance(tools, Mapping):
        items = tools.items()
    elif isinstance(tools, Iterable) and not isinstance(tools, (str, bytes)):
        items = ((getattr(tool, "id", None), tool) for tool in tools)
    else:
        raise ExecutorError("tools= 必须是 Mapping 或 ToolSpec 序列")
    for key, tool in items:
        tool_id = _text(_enum_value(key))
        if not tool_id:
            tool_id = _text(getattr(tool, "id", None))
        if not tool_id:
            continue
        mcp_name = getattr(tool, "mcp_name", None)
        if isinstance(tool, Mapping):
            mcp_name = tool.get("mcp_name", mcp_name)
        index[tool_id] = _text(mcp_name)
    return index

def _binding_tool(binding: Any) -> str:
    raw = binding.get("tool") if isinstance(binding, Mapping) else getattr(binding, "tool", None)
    value = _text(_enum_value(raw))
    if not value:
        raise ExecutorError("ToolBinding.tool 不能为空")
    if not _ID_RE.match(value):
        raise ExecutorError("ToolBinding.tool 必须是合法工具 id：%r" % (value,))
    return value

def _binding_attr(binding: Any, name: str, default: Any = None) -> Any:
    if isinstance(binding, Mapping):
        return binding.get(name, default)
    return getattr(binding, name, default)

def _select_binding(task_spec: Any, tool_index: Mapping[str, str]) -> Any:
    bindings = tuple(getattr(task_spec, "tools", ()) or ())
    if not bindings:
        return None
    required = [binding for binding in bindings if bool(_binding_attr(binding, "required", True))]
    candidates = required or list(bindings)
    for binding in candidates:
        try:
            tool_id = _binding_tool(binding)
        except ExecutorError:
            continue
        if tool_index.get(tool_id):
            return binding
    return candidates[0]

def _planned_tool(binding: Any, tool_index: Mapping[str, str]) -> PlannedTool:
    tool_id = _binding_tool(binding)
    mcp_name = _text(_binding_attr(binding, "mcp_name", "")) or tool_index.get(tool_id, "")
    raw_args = _binding_attr(binding, "args_template", None)
    if raw_args is None:
        raw_args = _binding_attr(binding, "args", None)
    if isinstance(raw_args, Mapping):
        args = {str(key): value for key, value in raw_args.items()}
    else:
        args = dict(ARGS_TEMPLATES.get(tool_id, DEFAULT_TOOL_ARGS))
    collects = _binding_attr(binding, "collects", None)
    collects_value = "" if collects is None else evidence_kind(collects)
    required = bool(_binding_attr(binding, "required", True))
    return PlannedTool(
        tool=tool_id,
        mcp_name=mcp_name,
        args=args,
        collects=collects_value,
        required=required,
    )

def _placeholders(command: str) -> tuple[str, ...]:
    return CMD.unfilled_placeholders(command)

def _upstream_problems(
    upstream: tuple[str, ...],
    evidence: Mapping[str, Any],
    signature: Any = None,
) -> tuple[GateProblem, ...]:
    problems: list[GateProblem] = []
    seen: set[str] = set()
    for kind in upstream:
        problem = PROD.upstream_problem(kind, evidence=evidence, signature=signature)
        if problem is None:
            continue
        if problem.rule_id in seen:
            continue
        seen.add(problem.rule_id)
        problems.append(problem)
    return tuple(problems)

def _dispatch_agent(
    bb: Any, task_spec: Any, renderer: Any
) -> tuple[str, str, tuple[GateProblem, ...], list[str]]:
    notes: list[str] = ["requires_agent_execution: 由 agent 执行，executor 不代跑"]
    problems: list[GateProblem] = []
    command = CMD.render_command(_text(getattr(task_spec, "command", "")), bb, task_spec)
    if command:
        notes.append("spec_command_is_guidance: agent 类 command 是执行提示，不保证单条可跑")
        unfilled = _placeholders(command)
        if unfilled:
            notes.append("unfilled_placeholders=%s" % ",".join(unfilled))
    addendum = _text(getattr(task_spec, "prompt_addendum", ""))
    if addendum:
        notes.append("prompt_addendum=%s" % addendum)
    if renderer is not None:
        prompt = _render(renderer, bb, task_spec)
        notes.append("prompt_source=renderer")
    else:
        prompt = _fallback_prompt(task_spec)
        notes.append("prompt_source=instrument_fallback")
        notes.append("renderer_not_injected: 注入 pipeline.render.render_task_card 可获得完整任务卡")
    if not prompt.strip():
        problems.append(
            rules.make(
                "executor.agent.no_prompt",
                message="executor=agent 但既没有注入 renderer，也没有 instrument/command 可下发",
                current="empty",
            )
        )
    return prompt, command, tuple(problems), notes

def _dispatch_mcp(
    task_spec: Any, tool_index: Mapping[str, str]
) -> tuple[PlannedTool | None, tuple[GateProblem, ...], list[str]]:
    notes: list[str] = ["mcp_call_not_made: executor 不 import MCP client、不调用工具"]
    problems: list[GateProblem] = []
    binding = _select_binding(task_spec, tool_index)
    if binding is None:
        problems.append(
            rules.make(
                "executor.mcp.no_tool",
                message="executor=mcp 但 task_spec.tools 为空：没有可派发的工具",
                current="0",
            )
        )
        return None, tuple(problems), notes
    tool = _planned_tool(binding, tool_index)
    if not tool.mcp_name:
        notes.append(
            "mcp_name_unresolved: 未注入 tools= 或 ToolSpec 无 mcp_name"
            "（tool id=%s；调用方需自行映射 MCP 名）" % tool.tool
        )
    spec_command = _text(getattr(task_spec, "command", ""))
    if spec_command:
        notes.append("spec_command(仅说明，不执行)=%s" % spec_command)
    return tool, tuple(problems), notes

def _dispatch_auto(
    bb: Any, task_spec: Any,
) -> tuple[str, tuple[GateProblem, ...], list[str]]:
    notes: list[str] = [
        "subprocess_plan_only: executor 不 import subprocess、不执行命令",
        "caller_executes_command: 命令已按 pipeline.command 渲染，运行期占位由调用方填",
    ]
    problems: list[GateProblem] = []
    command = CMD.render_command(_text(getattr(task_spec, "command", "")), bb, task_spec)
    if not command:
        problems.append(
            rules.make(
                "executor.auto.no_command",
                message="executor=auto 但 task_spec.command 为空：没有可执行的命令模板",
                current="empty",
            )
        )
        return "", tuple(problems), notes
    placeholders = _placeholders(command)
    if placeholders:
        notes.append("unfilled_placeholders=%s（运行期才知道，由调用方填）" % ",".join(placeholders))
    return command, tuple(problems), notes

def plan_execution(
    bb: Any,
    task_spec: Any,
    renderer: Any = None,
    tasks: Any = None,
    tools: Any = None,
    signature: Any = None,
) -> ExecutionPlan:
    spec = _resolve_spec(task_spec, tasks)
    kind = resolve_executor_mode(spec)
    explicit_mode = getattr(spec, "executor", None) is not None

    upstream = _kind_list(getattr(spec, "upstream", ()), "TaskSpec.upstream")
    downstream = _kind_list(getattr(spec, "downstream", ()), "TaskSpec.downstream")
    evidence = evidence_of(bb)

    blocked: list[GateProblem] = list(_upstream_problems(upstream, evidence, signature))
    notes: list[str] = []
    if not explicit_mode:
        notes.append("executor_inferred=%s（TaskSpec 未声明 executor）" % kind)
    if not upstream:
        notes.append("upstream_empty: 无入口证据要求（card/intake 类）")
    if not downstream:
        notes.append("expected_downstream_empty: 无完成判据（调用方自担）")

    prompt = ""
    command = ""
    tool: PlannedTool | None = None
    tool_index = _tool_index(tools)

    if kind == KIND_AGENT:
        prompt, command, problems, dispatch_notes = _dispatch_agent(bb, spec, renderer)
        blocked.extend(problems)
        notes.extend(dispatch_notes)
    elif kind == KIND_MCP:
        tool, problems, dispatch_notes = _dispatch_mcp(spec, tool_index)
        blocked.extend(problems)
        notes.extend(dispatch_notes)
    else:  # KIND_AUTO
        command, problems, dispatch_notes = _dispatch_auto(bb, spec)
        blocked.extend(problems)
        notes.extend(dispatch_notes)

    if blocked:
        notes.append("blocked_plan_not_executable: 先按 rule_id/how_to_satisfy 补齐，不要绕门")

    return ExecutionPlan(
        kind=kind,
        task_type=_task_type_of(spec),
        phase=_text(_enum_value(getattr(spec, "phase", ""))),
        gate=_text(getattr(spec, "gate", "")),
        hook_gates=_str_tuple(getattr(spec, "hook_gates", ()), "TaskSpec.hook_gates"),
        prompt=prompt,
        command=command,
        tool=tool,
        expected_downstream=downstream,
        blocked=tuple(blocked),
        notes=tuple(notes),
        retryable=bool(getattr(spec, "retryable", True)),
    )

def _artifact_present(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, Mapping):
        if "path" in value:
            return bool(str(value["path"]).strip())
        return bool(value)
    if isinstance(value, str):
        return bool(value.strip())
    path = getattr(value, "path", None)
    if path is not None:
        return bool(str(path).strip())
    return True

def _produced_map(artifacts: Any) -> dict[str, Any]:
    if artifacts is None:
        return {}
    if isinstance(artifacts, Mapping):
        out: dict[str, Any] = {}
        for key, value in artifacts.items():
            kind = evidence_kind(key)
            if _artifact_present(value):
                out[kind] = value
        return out
    if isinstance(artifacts, (str, C.ArtifactKind)):
        kind = evidence_kind(artifacts)
        return {kind: True}
    if not isinstance(artifacts, Iterable):
        raise ExecutorError("artifacts 必须是 Mapping 或 ArtifactRef/kind 序列")
    out = {}
    for item in artifacts:
        if isinstance(item, Mapping):
            if "kind" not in item:
                raise ExecutorError("artifacts 里的 Mapping 必须带 kind 字段")
            kind = evidence_kind(item["kind"])
            if _artifact_present(item):
                out[kind] = item
            continue
        if isinstance(item, (str, C.ArtifactKind)):
            out[evidence_kind(item)] = True
            continue
        kind_raw = getattr(item, "kind", None)
        if kind_raw is None:
            raise ExecutorError("artifacts 元素必须是 ArtifactRef/kind/Mapping，收到 %r" % (item,))
        kind = evidence_kind(kind_raw)
        if _artifact_present(item):
            out[kind] = item
    return out

def record_result(plan: Any, artifacts: Any) -> ExecutionResult:
    if not isinstance(plan, ExecutionPlan):
        raise ExecutorError("record_result 需要 ExecutionPlan，收到 %r" % type(plan).__name__)
    produced_map = _produced_map(artifacts)
    expected = tuple(plan.expected_downstream)
    produced = tuple(produced_map)
    missing = tuple(kind for kind in expected if kind not in produced_map)
    unexpected = tuple(kind for kind in produced if kind not in expected)
    blocked = tuple(plan.blocked)

    notes: list[str] = []
    if blocked:
        notes.append("plan_blocked_not_executable: 结果仅审计，不能当成功")
    if unexpected:
        notes.append("unexpected_artifacts=%s（不在 expected_downstream 里）" % ",".join(unexpected))
    if not expected and plan.executable:
        notes.append("expected_downstream_empty: 无完成判据，ok 仅代表未发现缺口")

    return ExecutionResult(
        kind=plan.kind,
        ok=(not blocked) and (not missing),
        produced=produced,
        missing=missing,
        unexpected=unexpected,
        blocked=blocked,
        notes=tuple(notes),
    )

class Executor:

    def __init__(self, renderer: Any = None, tasks: Any = None, tools: Any = None) -> None:
        self.renderer = renderer
        self.tasks = tasks
        self.tools = tools

    def plan(self, bb: Any, task_spec: Any) -> ExecutionPlan:
        return plan_execution(
            bb, task_spec, renderer=self.renderer, tasks=self.tasks, tools=self.tools
        )

    def record(self, plan: ExecutionPlan, artifacts: Any) -> ExecutionResult:
        return record_result(plan, artifacts)
