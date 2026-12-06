#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""executor —— 统一执行器契约（P5-E，**纯新增、不接运行时**）。

职责只有一件：把 ``TaskSpec`` 的「动作契约」翻译成**一份可审计的 ExecutionPlan**，
再在产物回来后判定 downstream 是否齐全。它**不执行**任何东西：

- 不读文件、不读卡、不写盘、不 print（纯函数；黑板书/契约由调用方传入）；
- 不调用 MCP、不起子进程、不 import engine（pipeline 层只依赖 ``contracts``）；
- 不调用真实 gate（upstream 存在性由本模块校验，谓词/新鲜度仍归 gate）。

## 四步流水（设计 v2 §0.2 / P5-TASK-MODEL）

1. **validate**：``task_spec.upstream`` 是否都在 ``bb.evidence``；缺一项 →
   ``ExecutionPlan.blocked`` 非空（每条带 ``rule_id / how_to_satisfy / retry_hint``）；
2. **render**：``executor=agent`` 时生成 agent 要执行的 prompt —— 注入的
   ``renderer(bb, task_spec)``（P5-C ``pipeline.render.render_task_card``）优先，
   否则退回 ``instrument + command`` 文本（**不读** ``prompts/tasks/*.md``）；
3. **dispatch**：按 ``task_spec.executor`` 生成三种 plan（``agent/mcp/auto``），
   只填字段，不落地；
4. **record**：``record_result(plan, artifacts)`` 校验 downstream 齐全，返回
   ``ExecutionResult``（ok/missing/produced/unexpected），不写盘。

## 三种模式边界

========  ============================  ==========================  ==========================
kind      输入                           plan 填什么                 不做什么
========  ============================  ==========================  ==========================
agent     instrument + command           prompt（renderer 或回退）+  不替 agent 改文件/执行命令
                                        command + notes=需 agent 执行
mcp       tools: tuple[ToolBinding]      tool（id/mcp_name/args 模板） 不 import MCP client、不调用
auto      command 模板                   command + unfilled 占位提示   不起子进程、不 import subprocess
========  ============================  ==========================  ==========================

## 与 P5-A / P5-B / P5-C 的接口对齐（**不 import 未合入分支**）

本模块用鸭子类型读取 ``TaskSpec``（``task_spec.task_type / phase / purpose /
upstream / downstream / tools / gate / hook_gates / command / executor /
fallback / retryable / instrument / prompt_addendum``），字段与 P5-A
``wip/p5-task-model`` 的 ``pipeline.task_registry.TaskSpec`` 逐字对齐；
``executor`` 接受 P5-A 的 ``Executor`` 枚举或 ``"agent"/"mcp"/"auto"`` 字符串。
fake TaskSpec / fake Blackboard 足以测试（见 ``Plugins/ops/tests/test_executor.py``）。

## 命名提醒

本模块的 :class:`Executor` 是**执行器门面**（plan/record）；P5-A
``task_registry.Executor`` 是**派发方式枚举**。合入后 import 时建议::

    from pipeline.executor import Executor as ExecutorRunner
    from pipeline.task_registry import Executor as ExecutorMode
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import contracts as C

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

#: 契约版本（进报告/快照，便于合入时对账）。
POLICY_ID = "P5-E/executor-v0"

#: 三种派发方式（= P5-A ``task_registry.Executor`` 枚举的取值，只增不改）。
KIND_AGENT = "agent"      # prompt + command 交给 agent 执行（写实现/改 candidates）
KIND_MCP = "mcp"          # 经 MCP 工具执行（isa_probe / distill_knowledge）
KIND_AUTO = "auto"        # 由调用方跑 command（脚本/CLI 动作，如 loop.py run）

EXECUTION_KINDS: tuple[str, ...] = (KIND_AGENT, KIND_MCP, KIND_AUTO)

#: 过渡期默认派发方式：与 P5-A 12 个 ``task.py`` 的声明**逐条一致**
#: （base ``wip/p5-task-model`` @80321b4 实测）。仅当 fake/旧 TaskSpec 缺
#: ``executor`` 字段时使用；真 TaskSpec 必须显式声明，不许靠猜。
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

#: MCP 工具的 args **模板**（``<...>`` 占位保持原样：executor 不渲染、不读卡）。
#: 未登记的 MCP 工具退回 :data:`DEFAULT_TOOL_ARGS`，由调用方补 args。
ARGS_TEMPLATES: dict[str, dict[str, Any]] = {
    "isa_probe": {
        "so_path": "<build>/ship.so",
        "kernel": "<kernel>",
        "expect": "<isa_expect>",
    },
    "distill_knowledge": {"card": "<card>"},
}
DEFAULT_TOOL_ARGS: dict[str, Any] = {"card": "<card>"}

#: command 里的占位（``<tag>`` / ``{card}``）：只提示，不渲染（渲染归引擎/调用方）。
_PLACEHOLDER_RE = re.compile(r"<([A-Za-z_][\w.-]*)>|\{([A-Za-z_][\w.]*)\}")

#: artifact kind / 工具 id 的合法写法（``contracts`` 口径：小写 snake_case）。
_ARTIFACT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_ID_RE = _ARTIFACT_KEY_RE

#: executor 派发方式允许的写法。
_KIND_RE = re.compile(r"^[a-z]+$")


class ExecutorError(ValueError):
    """executor 契约不合法（未知 executor / 非法 task_spec / renderer 非法返回）。

    fail-closed：宁可炸，不许静默退回某个默认派发方式（否则等于绕门）。
    """


def _text(value: Any) -> str:
    """把可空字段归一成 str（``None`` → 空串；其它类型 reject）。"""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ExecutorError("期望 str，收到 %r（类型 %s）" % (value, type(value).__name__))
    return value.strip()


def _enum_value(raw: Any) -> Any:
    """取枚举成员的 ``.value``（P5-A 的 TaskType/Phase/Executor/ArtifactKind 都是 str Enum）。"""
    return getattr(raw, "value", raw)


def evidence_kind(raw: Any) -> str:
    """归一一个 artifact kind：``ArtifactKind`` 或裸字符串 → 规范字符串值。

    只认 ``^[a-z][a-z0-9_]*$``（与 ``contracts.ArtifactKind`` 口径一致）；
    空串/未知类型直接抛 :class:`ExecutorError`（不猜、不静默丢弃）。
    """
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
    """``upstream/downstream`` 归一成 ``tuple[str, ...]``（保持声明顺序）。"""
    if raw is None:
        return ()
    if isinstance(raw, (str, C.ArtifactKind)):
        return (evidence_kind(raw),)
    if not isinstance(raw, Iterable):
        raise ExecutorError("%s 必须是可迭代的 ArtifactKind 序列，收到 %r" % (where, raw))
    return tuple(evidence_kind(item) for item in raw)


def _str_tuple(raw: Any, where: str) -> tuple[str, ...]:
    """``hook_gates`` 之类的 str 元组归一（保持顺序，去空）。"""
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
    """从 Blackboard 取证据表并归一成 ``dict[str, ArtifactRef]``（只读，不复制）。

    接受的形态（便于 fake / 真实黑板书 / to_dict 快照）：

    - 真实 ``pipeline.blackboard.Blackboard``（有 ``.evidence`` 属性）；
    - ``SimpleNamespace(evidence={...})`` / ``Decision`` 上挂的 dict；
    - ``{"evidence": {...}, ...}`` 的 Blackboard.to_dict() 形态；
    - 直接传 ``{ArtifactKind.X: ref}`` 证据表（测试便利，**已文档化**）。

    只判「在不在」，**不判新鲜度**（freshness/sha/ttl 归 gate，见 P4-C）。
    """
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
    return {evidence_kind(key): ref for key, ref in raw.items()}


def _coerce_kind(raw: Any, where: str = "executor") -> str:
    """把派发方式归一成 ``agent/mcp/auto``；未知值抛错（**不猜**）。"""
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
    """读 ``task_spec.task_type``（TaskType 枚举或字符串）→ 小写规范名。"""
    value = _enum_value(getattr(task_spec, "task_type", ""))
    if not isinstance(value, str):
        raise ExecutorError("task_spec.task_type 必须是 str/TaskType，收到 %r" % (value,))
    value = value.strip().lower()
    if not value:
        raise ExecutorError("task_spec.task_type 不能为空")
    return value


def resolve_executor_mode(task_spec: Any) -> str:
    """决定本次派发方式（``agent/mcp/auto``）。

    优先级：

    1. ``task_spec.executor``（P5-A 必填字段；``Executor`` 枚举或字符串）；
    2. 缺该字段时按 :data:`DEFAULT_EXECUTOR_BY_TASK` 推导（fake / 旧契约过渡），
       并在 plan.notes 标 ``executor_inferred``；
    3. 未知 task_type 再按「有 command → auto；有 tools → mcp；否则 agent」兜底。

    显式值非法时抛 :class:`ExecutorError`（fail-closed，不退回默认）。
    """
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


# ---------------------------------------------------------------------------
# 契约结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateProblem:
    """一条阻塞项（``GateProblem`` 简版；字段对齐 P5-B ``pipeline.decision.GateProblem``）。

    与 P5-B 的差别只有一处：executor 额外带 ``retry_hint``（可执行的重试提示），
    因为 executor 的 blocked 直接面向「下一步怎么重试」，而 gate 的 blocked 面向
    「规则为什么不过」。合入 P5-B 后可无损收窄（多出的字段是增量）。
    """

    rule_id: str
    severity: str = "block"
    message: str = ""
    threshold: str = ""
    current: str = ""
    how_to_satisfy: str = ""
    retryable: bool = True
    retry_hint: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ExecutorError("GateProblem.rule_id 不能为空（阻塞必须可报告）")
        if self.severity not in ("block", "warn"):
            raise ExecutorError("GateProblem.severity 只允许 block/warn：%r" % (self.severity,))
        if not isinstance(self.retryable, bool):
            raise ExecutorError("GateProblem.retryable 必须是布尔")

    def to_json(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "threshold": self.threshold,
            "current": self.current,
            "how_to_satisfy": self.how_to_satisfy,
            "retryable": self.retryable,
            "retry_hint": self.retry_hint,
        }


@dataclass(frozen=True)
class PlannedTool:
    """``plan.tool``：一次 MCP 工具派发的 planned 形态（``ToolBinding`` 的显式化）。

    字段 = P5-A ``ToolBinding`` 的 ``tool/collects/required`` + 派发所需的
    ``mcp_name`` 与 ``args`` 模板。``args`` 里的 ``<...>`` 占位**不渲染**
    （executor 不读卡；由调用方/MCP client 填）。
    """

    tool: str
    mcp_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    collects: str = ""
    required: bool = True

    @property
    def id(self) -> str:
        """别名：工具 id（= ``ToolBinding.tool``）。"""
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
    """一次 task 的执行计划（**只描述、不执行**）。

    :param kind: ``agent`` / ``mcp`` / ``auto``（= P5-A ``Executor`` 枚举值）；
    :param prompt: 仅 agent：renderer 渲染的任务卡，或 instrument+command 回退文本；
    :param command: auto 的 command 模板 / agent 的命令提示；**mcp 恒为空**；
    :param tool: 仅 mcp：要派发的工具（id / mcp_name / args 模板）；
    :param expected_downstream: 本 task 必须产出的 artifact kind（完成判据）；
    :param blocked: 入口校验/派发契约问题；**非空 = 不可执行**（executable=False）；
    :param notes: 审计备注（prompt 来源、inferred、未渲染占位、不执行的声明等）。
    """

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
        """没有 blocked 才允许派发（缺上游的证据不许带着走）。"""
        return not self.blocked

    def to_json(self) -> dict[str, Any]:
        """JSON 可序列化的审计快照（字段顺序固定，便于快照/对账）。"""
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
            "blocked": [problem.to_json() for problem in self.blocked],
            "executable": self.executable,
            "retryable": self.retryable,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ExecutionResult:
    """一次 task 的结果登记（**纯判定，不写盘**）。

    :param ok: ``plan.blocked`` 为空 **且** ``missing`` 为空；
    :param produced: 实际收到的 artifact kind（按输入顺序）；
    :param missing: ``expected_downstream`` 里缺的（按声明顺序）；
    :param unexpected: 收到但不在 ``expected_downstream`` 里的（只提示，不判失败）。
    """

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
            "blocked": [problem.to_json() for problem in self.blocked],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 入参读取助手（全部只读；鸭子类型，不 import engine/P5 分支）
# ---------------------------------------------------------------------------


def _resolve_spec(task_spec: Any, tasks: Any) -> Any:
    """允许 ``task_spec`` 是 TaskSpec 对象，或 task_type 字符串（配合注入 ``tasks=``）。"""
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
    """从注入的 ``tasks=`` 找一条 TaskSpec（Mapping / 序列 / 带 spec_for 的注册表）。"""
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
    """读 instrument 的一个字段（支持 dataclass 属性或 Mapping）。"""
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
    """未注入 renderer 时的 agent prompt：``instrument + command`` 文本（不读文件）。

    这是**降级路径**：renderer（P5-C ``render_task_card``）不可用时，至少把
    ``TaskSpec.instrument`` 的目标/步骤/验收/禁止/输出契约和 command 交给 agent。
    """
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
            # 没有任何可下发的内容：不许拿一个只有标题的空 prompt 去骗过校验。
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
    """调用注入的 renderer（P5-C ``render_task_card(bb, task_spec)``），校验返回 str。"""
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
    """注入的工具注册表 → ``{tool_id: mcp_name}``（只建索引，不解析、不调用）。"""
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
    """读 ToolBinding 的工具 id（dataclass ``.tool`` 或 Mapping ``tool``）。"""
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
    """选出 mcp 派发的那一条 ToolBinding：required 优先、能解析 mcp_name 的优先。"""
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
    """列出 command 里未渲染的 ``<tag>`` / ``{card}`` 占位（只提示，不填）。"""
    found: list[str] = []
    for match in _PLACEHOLDER_RE.finditer(command):
        token = "<%s>" % (match.group(1) or match.group(2))
        if token not in found:
            found.append(token)
    return tuple(found)


# ---------------------------------------------------------------------------
# 入口校验
# ---------------------------------------------------------------------------


def _upstream_problems(
    upstream: tuple[str, ...], evidence: Mapping[str, Any]
) -> tuple[GateProblem, ...]:
    """``task_spec.upstream ⊆ bb.evidence``；每一项缺失各报一条（可一次补齐）。"""
    problems: list[GateProblem] = []
    for kind in upstream:
        if kind in evidence and evidence[kind] is not None:
            continue
        problems.append(
            GateProblem(
                rule_id="executor.upstream.missing.%s" % kind,
                severity="block",
                message="task_spec.upstream 缺证据：%s 不在 bb.evidence" % kind,
                threshold="task_spec.upstream ⊆ bb.evidence",
                current="missing",
                how_to_satisfy=(
                    "先产出 %s 并把 ArtifactRef 写入 Blackboard.evidence[%s]"
                    "（工具取 tools/registry.py 里 collects=%s 的 ToolSpec）" % (kind, kind, kind)
                ),
                retryable=True,
                retry_hint="补齐 %s 后重新 plan_execution；缺上游的动作不许派发（不绕门）" % kind,
            )
        )
    return tuple(problems)


def _dispatch_agent(
    bb: Any, task_spec: Any, renderer: Any
) -> tuple[str, str, tuple[GateProblem, ...], list[str]]:
    """agent 派发：prompt（renderer 或 instrument+command 回退）+ command。"""
    notes: list[str] = ["requires_agent_execution: 由 agent 执行，executor 不代跑"]
    problems: list[GateProblem] = []
    command = _text(getattr(task_spec, "command", ""))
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
            GateProblem(
                rule_id="executor.agent.no_prompt",
                severity="block",
                message="executor=agent 但既没有注入 renderer，也没有 instrument/command 可下发",
                threshold="prompt 非空（renderer 或 instrument 或 command）",
                current="empty",
                how_to_satisfy=(
                    "给该 task 写 prompts/tasks/<task>.md（instrument 六字段），"
                    "或在 plan_execution(..., renderer=pipeline.render.render_task_card) 注入渲染器"
                ),
                retryable=True,
                retry_hint="补 instrument/renderer 后重新 plan_execution；空 prompt 不许派给 agent",
            )
        )
    return prompt, command, tuple(problems), notes


def _dispatch_mcp(
    task_spec: Any, tool_index: Mapping[str, str]
) -> tuple[PlannedTool | None, tuple[GateProblem, ...], list[str]]:
    """mcp 派发：给出 tool id / mcp_name / args 模板；**不调用 MCP**。"""
    notes: list[str] = ["mcp_call_not_made: executor 不 import MCP client、不调用工具"]
    problems: list[GateProblem] = []
    binding = _select_binding(task_spec, tool_index)
    if binding is None:
        problems.append(
            GateProblem(
                rule_id="executor.mcp.no_tool",
                severity="block",
                message="executor=mcp 但 task_spec.tools 为空：没有可派发的工具",
                threshold="tools 至少 1 条 ToolBinding",
                current="0",
                how_to_satisfy="在 task 契约里声明 ToolBinding(tool=<id>, collects=<ArtifactKind>)",
                retryable=True,
                retry_hint="补工具绑定后重新 plan_execution；mcp 模式必须有 tool",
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
        # MCP 的 command 是给人读的调用说明，**不能**当子进程命令执行。
        notes.append("spec_command(仅说明，不执行)=%s" % spec_command)
    return tool, tuple(problems), notes


def _dispatch_auto(
    task_spec: Any,
) -> tuple[str, tuple[GateProblem, ...], list[str]]:
    """auto 派发：只给出 command 模板；**不起子进程**。"""
    notes: list[str] = [
        "subprocess_plan_only: executor 不 import subprocess、不执行命令",
        "caller_executes_command: 由引擎/调用方负责渲染占位并执行",
    ]
    problems: list[GateProblem] = []
    command = _text(getattr(task_spec, "command", ""))
    if not command:
        problems.append(
            GateProblem(
                rule_id="executor.auto.no_command",
                severity="block",
                message="executor=auto 但 task_spec.command 为空：没有可执行的命令模板",
                threshold="command 非空",
                current="empty",
                how_to_satisfy="在 task 契约里写 command 模板（含 python3 -I ... -C <card> 形式）",
                retryable=True,
                retry_hint="补 command 后重新 plan_execution；auto 模式必须给命令",
            )
        )
        return "", tuple(problems), notes
    placeholders = _placeholders(command)
    if placeholders:
        notes.append("unfilled_placeholders=%s（由调用方/引擎渲染）" % ",".join(placeholders))
    return command, tuple(problems), notes


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def plan_execution(
    bb: Any,
    task_spec: Any,
    renderer: Any = None,
    tasks: Any = None,
    tools: Any = None,
) -> ExecutionPlan:
    """把 ``TaskSpec`` 翻译成 :class:`ExecutionPlan`（**纯函数、不执行**）。

    :param bb: Blackboard（或 fake：映射/命名空间）；只读 ``evidence``；
    :param task_spec: P5-A ``TaskSpec``（鸭子类型）或 task_type 字符串（配合 ``tasks=``）；
    :param renderer: 可选 ``render_task_card(bb, task_spec) -> str``（P5-C）；
        未注入时 agent prompt 走 instrument+command 回退；
    :param tasks: 可选 task 注册表（Mapping / 序列 / 带 ``spec_for`` 的对象）；
    :param tools: 可选工具注册表（Mapping / ToolSpec 序列），用于解析 MCP 名。

    返回值：``ExecutionPlan``；``blocked`` 非空 → ``executable=False``。
    任何非法入参（未知 executor / 非法 kind / renderer 非 str）都抛
    :class:`ExecutorError`（fail-closed，不静默退回默认派发）。
    """
    spec = _resolve_spec(task_spec, tasks)
    kind = resolve_executor_mode(spec)
    explicit_mode = getattr(spec, "executor", None) is not None

    upstream = _kind_list(getattr(spec, "upstream", ()), "TaskSpec.upstream")
    downstream = _kind_list(getattr(spec, "downstream", ()), "TaskSpec.downstream")
    evidence = evidence_of(bb)

    blocked: list[GateProblem] = list(_upstream_problems(upstream, evidence))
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
        command, problems, dispatch_notes = _dispatch_auto(spec)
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
    """artifact 引用是否「真的产出了」：None/False/空串/空容器/空 path → 未产出。"""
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
    """把 ``artifacts`` 归一成 ``{kind: 原始引用}``（只收真正产出的项）。

    接受：``{ArtifactKind|str: ArtifactRef|path|True}``、``Iterable[ArtifactRef|str]``、
    单个 kind 字符串。未知形态抛 :class:`ExecutorError`（不静默丢弃产物）。
    """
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
    """登记一次执行结果：``downstream`` 是否齐全（**纯函数、不写盘**）。

    - ``plan.blocked`` 非空 → ``ok=False``（计划本就不可执行；结果只作审计）；
    - ``expected_downstream`` 里缺的按声明顺序进 ``missing``；
    - 多出来的产物进 ``unexpected``（只提示，不判失败——不惩罚额外证据）。

    不修改 ``plan``/``artifacts``，不读盘、不 print。
    """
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
    """统一执行器门面（P5-E）：只做 ``plan`` / ``record``，**不执行、不写盘**。

    与 P5-A ``task_registry.Executor``（派发方式枚举）不是一回事，导入时建议
    ``from pipeline.executor import Executor as ExecutorRunner``。

    用法::

        runner = Executor(renderer=render_task_card)
        plan = runner.plan(bb, task_spec)          # validate + dispatch
        if plan.executable:
            ...                                     # 调用方真正执行（agent/mcp/auto）
        result = runner.record(plan, artifacts)     # 校验 downstream 是否齐全
    """

    def __init__(self, renderer: Any = None, tasks: Any = None, tools: Any = None) -> None:
        self.renderer = renderer
        self.tasks = tasks
        self.tools = tools

    def plan(self, bb: Any, task_spec: Any) -> ExecutionPlan:
        """= :func:`plan_execution`（带本实例的注入项）。"""
        return plan_execution(
            bb, task_spec, renderer=self.renderer, tasks=self.tasks, tools=self.tools
        )

    def record(self, plan: ExecutionPlan, artifacts: Any) -> ExecutionResult:
        """= :func:`record_result`（纯判定，不写盘）。"""
        return record_result(plan, artifacts)
