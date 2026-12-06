#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compose —— P5-F 组合层：signature → decision → execution → prompt（纯新增、不接运行时）。

一条**影子流水线**：喂一个 :class:`~pipeline.blackboard.Blackboard`，拿一份可审计的
:class:`ComposeResult`::

    Blackboard
      │ signature(bb)                        P5-B 状态投影（11 个布尔，唯一真源）
      │ next_task(bb)                        P5-B 决策表 → Decision(task/blocked/reasons/command)
      │ _resolve_spec(decision.task)          Decision.task(最小契约) → P5-A TaskSpec
      │ plan_execution(bb, spec)             P5-E 执行契约 → ExecutionPlan(kind/prompt/command/tool/blocked)
      │ render_prompt(bb, spec)              P5-C 整轮 prompt（≤100 行；renderer 可注入）
      ▼
    ComposeResult(signature, decision, execution, prompt, blocked, notes)

三层职责边界（本模块只做「接线 + 降级」，不重算任何一层）：

================  ==========================  ====================================
层                唯一真源                    组合层怎么用
================  ==========================  ====================================
状态              ``decision.signature``      原样透传，不做二次解释
路由              ``decision.next_task``      原样保留 decision/blocked；不重排优先级
执行              ``executor.plan_execution`` 注入 P5-A TaskSpec（不拿 Decision.task 顶替）
渲染              ``render.render_prompt``    用只读视图把 Decision.blocked 接进任务卡
================  ==========================  ====================================

**组合层补的三处跨分支「缝」（均不改对方代码，merge 时记录在 docs/design/P5-COMPOSE.md）**：

1. ``Decision.task`` 是 12 类**最小契约**（无 tools/instrument/executor/fallback），
   而 P5-E/P5-C 要的是 P5-A ``TaskSpec``（含工具、instrument、派发方式）。
   → 按 task_type 从 ``task_registry.TASKS`` 解析；解析不到才退 ``Decision.task``
   并在 notes 记 ``task_spec_fallback``（不静默）。**层间类型契约**：
   ``Decision.task`` 是 :class:`pipeline.decision.Task`（≠ ``TaskSpec``），
   组合层是二者唯一映射点；``Action.task_type`` 由 ``contracts.ACTION_KIND_BY_TASK``
   映射（见 ``Decision.to_action()``），不另建词表。
2. P5-F 报告 S2（FIX1 已修）：P5-C 的自动任务卡从 ``bb.next_action.blocked`` 取
   GateProblem，而 ``contracts.Action`` 原无该字段。现在 ``Action.blocked`` 是契约
   字段，``Decision.to_action()`` 负责填充；组合层只把真 ``Action`` 包进只读视图并
   补 render 还需要的 ``retry_hint`` / ``reasons``，不再伪造 Action。
3. P5-F 报告 S3（FIX1 已修）：P5-A ``card.upstream=(SPEC,)`` 与设计附录 A 的
   「card upstream=—（task.md/reference）」矛盾 → 已改为 ``upstream=()`` +
   ``external_inputs=("task.md","reference")``（不参与 evidence 校验）。
   组合层仍保留 ``upstream_overlap`` 审计备注（claim/deliver 等 artifact 双挂）。

纯函数约束（测试用 AST + 运行期双重锁）：

- 不执行任何动作、不写盘、不 print、不改入参（只读黑板与 prompt 模板）；
- 缺 prompt / 缺模板文件 / renderer 抛错 → **降级不抛**：prompt 置空 + notes，
  agent 类 task 追加 ``compose.prompt.missing`` 阻塞项（空 prompt 不许派给 agent）；
- 唯一允许抛的异常是调用方错误（bb 不是 Blackboard → ``TypeError``，由 decision 层抛）。

绝不做的（硬边界）：不 import ``engine/*``、不注册 CLI、不改 loop/nextstep/hooks、
不执行工具/命令、不落盘（``to_json()`` 只返回 dict）。
"""
from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import contracts as C
from . import decision as D
from . import executor as EX

__all__ = [
    "POLICY_ID",
    "MAX_PROMPT_LINES",
    "ComposeProblem",
    "ComposeResult",
    "plan_next",
]

#: 契约版本（进报告/快照，便于后来者对上实现）。
POLICY_ID = "P5-F/compose-v0"

#: 整轮 prompt 行数上限（与 ``render.MAX_PROMPT_LINES`` 同源；测试锁一致）。
MAX_PROMPT_LINES = 100

#: compose 级阻塞项规则名前缀（与 decision/execution 的 rule_id 名字空间分开）。
RULE_PROMPT_MISSING = "compose.prompt.missing"


# ---------------------------------------------------------------------------
# 跨分支视图：把本轮 Decision 接进 P5-C 的 next_action
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _DecisionActionView:
    """下一动作视图：真 :class:`contracts.Action` + render 需要的两个补充字段。

    FIX1（P5-F 报告 S2 修复）之后，``contracts.Action`` 已带 ``blocked`` 字段，
    ``decision.Decision.to_action()`` 负责填充；组合层不再需要"假 Action"：
    ``kind`` / ``task_type`` / ``blocked`` / ``command`` 全部从真 ``Action`` 透传，
    只补 P5-C 任务卡还要读的 ``retry_hint`` 与 ``reasons``（Action 无这两个字段）。
    构造时不改入参、不写盘；原黑板 ``next_action`` 不被覆盖（由 Mapping 视图兜住）。
    """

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
        """按 ``Decision.to_action()``（Decision→Action 唯一映射）投影本轮动作。"""
        return cls(
            action=decision.to_action(),
            retry_hint=str(getattr(decision, "retry_hint", "") or ""),
            reasons=tuple(getattr(decision, "reasons", ()) or ()),
        )


class _DecisionBlackboard(Mapping):
    """只读黑板视图：其它字段透传，``next_action`` 覆盖为本轮动作视图。

    ``next_action`` 的值是 :class:`_DecisionActionView`（真 ``contracts.Action``
    + ``retry_hint``/``reasons``）。P5-C ``render`` 的 ``_field()`` 同时接受
    Mapping 与对象属性；本视图实现 ``Mapping`` 协议即可让两套取数方式都工作
    （``_as_object()`` 会把 Mapping 归一成 ``SimpleNamespace`` 再交给 P5-A 的
    ``prompt_key`` 判定，所以键必须是黑板的真实字段名）。构造时不复制、
    不修改原黑板（原 ``next_action`` 保持原样）。
    """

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


# ---------------------------------------------------------------------------
# ComposeProblem / ComposeResult
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ComposeProblem:
    """组合层自己发现的阻塞项（目前只有「agent 缺 prompt」一类）。

    与 P5-B ``decision.GateProblem`` / P5-E ``executor.GateProblem`` 字段对齐
    （``rule_id/severity/message/threshold/current/how_to_satisfy/retryable``），
    但不混用它们的类型：``ComposeResult.blocked`` 统一加 ``source`` 标注。
    """

    rule_id: str
    severity: str = "block"
    message: str = ""
    threshold: str = ""
    current: str = ""
    how_to_satisfy: str = ""
    retryable: bool = True
    source: str = "compose"

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("ComposeProblem.rule_id 不能为空")
        if self.severity not in ("block", "warn"):
            raise ValueError("ComposeProblem.severity 只允许 block/warn")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
            "threshold": self.threshold,
            "current": self.current,
            "how_to_satisfy": self.how_to_satisfy,
            "retryable": self.retryable,
        }


def _problem_dict(source: str, problem: Any) -> dict[str, Any]:
    """把 decision/executor/compose 的 GateProblem 投影成带来源的 JSON 条目。"""
    return {
        "source": source,
        "rule_id": str(getattr(problem, "rule_id", "") or ""),
        "severity": str(getattr(problem, "severity", "block") or "block"),
        "message": str(getattr(problem, "message", "") or ""),
        "threshold": str(getattr(problem, "threshold", "") or ""),
        "current": str(getattr(problem, "current", "") or ""),
        "how_to_satisfy": str(getattr(problem, "how_to_satisfy", "") or ""),
        "retryable": bool(getattr(problem, "retryable", True)),
    }


def _spec_summary(spec: Any) -> dict[str, Any] | None:
    """TaskSpec 摘要（不 dump instrument 正文，避免 to_json 变重）。"""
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
    """组合层唯一输出（纯数据，可 JSON 往返；不含任何执行副作用）。

    :param signature: P5-B 的 :class:`decision.StateSignature`（11 布尔）
    :param decision: P5-B 的 :class:`decision.Decision`（task/blocked/reasons/command）
    :param execution: P5-E 的 :class:`executor.ExecutionPlan`（kind/prompt/command/tool/blocked）
    :param task_spec: 用于执行/渲染的 P5-A ``TaskSpec``（解析不到时为 ``Decision.task`` 兜底）
    :param prompt: P5-C 整轮 prompt（缺模板/渲染失败时降级为空串，不抛）
    :param prompt_key: ``stop/blocked/has_champion/has_candidate/no_candidate`` 之一
    :param prompt_source: ``pipeline.render.render_prompt`` / ``injected`` / ``""``
    :param render_error: 渲染降级时的异常摘要（成功为空串）
    :param notes: 审计备注（规则/降级/契约差异；单行、不重复）
    :param problems: 组合层自己的阻塞项（如 agent 缺 prompt）
    """

    signature: D.StateSignature
    decision: D.Decision
    execution: EX.ExecutionPlan
    #: 执行/渲染用的 P5-A ``TaskSpec``；注册表坏时是 ``Decision.task`` 兜底（duck-typed）。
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

    # -- 便捷视图 ---------------------------------------------------------
    @property
    def task_type(self) -> str:
        return str(getattr(self.decision, "task_type", "") or "")

    @property
    def kind(self) -> str:
        return str(getattr(self.execution, "kind", "") or "")

    @property
    def executable(self) -> bool:
        """三层 blocked 全空才可执行（decision/execution/compose 任一有阻塞即不可执行）。"""
        return not self.blocked

    @property
    def blocked(self) -> tuple[dict[str, Any], ...]:
        """汇总阻塞项（按 decision → execution → compose 顺序，带 ``source``）。"""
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
        """可落盘/可快照的 JSON 形态（prompt 只给摘要，正文留在 ``.prompt``）。"""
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


# ---------------------------------------------------------------------------
# 惰性依赖：任务注册表 / render（模块级 import 会读 prompts/，降级时不能把 compose 搞挂）
# ---------------------------------------------------------------------------
def _load_tasks() -> tuple[Any, Any, str]:
    """惰性加载 P5-A 任务注册表 → ``(tasks_mapping, module, note)``；失败返回空 + note。"""
    try:
        from . import task_registry as TR

        return TR.TASKS, TR, ""
    except Exception as exc:  # noqa: BLE001 - 注册表坏掉只降级，不能让 compose 不可用
        return None, None, "task_registry_unavailable: %s: %s" % (
            type(exc).__name__,
            exc,
        )


def _load_render() -> Any:
    """惰性加载 P5-C render（它 import task_registry，registry 坏时整体不可用）。"""
    try:
        from . import render as R

        return R
    except Exception:  # noqa: BLE001 - render 是可选渲染器；缺了只降级 prompt
        return None


def _task_key(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _lookup_spec(tasks: Any, task_type: str) -> Any:
    """从 ``tasks``（Mapping / 序列 / 带 ``spec_for`` 的注册表）取一条 TaskSpec。"""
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


# ---------------------------------------------------------------------------
# 三个子步骤（全部只读；失败降级不抛）
# ---------------------------------------------------------------------------
def _resolve_spec(decision: D.Decision, tasks: Any) -> tuple[Any, list[str]]:
    """``Decision.task``（P5-B 最小契约）→ 执行/渲染用的 ``TaskSpec``；缺则兜底 + note。

    类型契约：``decision.task`` 是 :class:`decision.Task`（12 类最小契约，
    无 tools/instrument/executor），**不是** P5-A ``TaskSpec``；本函数按
    ``task_type`` 从注册表取权威 ``TaskSpec``（唯一映射点）。兜底时返回
    ``Decision.task``（duck-typed），并在 notes 里显式记 ``task_spec_fallback``。
    ``external_inputs`` 只做展示、不参与 evidence 校验（executor 只校验 upstream）。
    """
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
            "组合层只记录不修复）"
            % (task_type, ",".join(_task_key(kind) for kind in overlap))
        )
    return spec, notes


def _card_renderer(render_module: Any) -> Callable[[Any, Any], str] | None:
    """P5-E agent 任务卡渲染器（P5-C ``render_task_card``）；不可用时返回 None（回退 instrument）。"""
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
    """任务卡渲染失败（内部信号；plan_execution 会把它包成 ExecutorError）。"""


def _render_prompt(
    view: Any,
    spec: Any,
    renderer: Any,
    render_module: Any,
) -> tuple[str, str, str, str]:
    """渲染整轮 prompt → ``(prompt, prompt_key, source, error)``；失败返回空串 + error。"""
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


# ---------------------------------------------------------------------------
# 唯一入口
# ---------------------------------------------------------------------------
def plan_next(
    bb: Any,
    *,
    tasks: Any = None,
    renderer: Callable[[Any, Any], str] | None = None,
    card_renderer: Callable[[Any, Any], str] | None = None,
    tools: Any = None,
    stop_policy: Callable[[Any], Any] | None = None,
) -> ComposeResult:
    """**唯一入口**：Blackboard → :class:`ComposeResult`（纯函数、不执行、不写、不 print）。

    Parameters
    ----------
    bb
        :class:`pipeline.blackboard.Blackboard`（**唯一合法输入**；其它类型由
        :func:`decision.signature` 抛 ``TypeError``，编程错误不吞）。
    tasks
        12 条 task 契约（``{task_type: TaskSpec}`` / 序列 / 带 ``spec_for`` 的注册表）。
        缺省惰性读 P5-A ``task_registry.TASKS``；注册表坏了退 :data:`decision.DEFAULT_TASKS`。
    renderer
        整轮 prompt 渲染器 ``renderer(bb, task_spec) -> str``；缺省
        :func:`pipeline.render.render_prompt`。注入替身即可离线测试/降级演练。
    card_renderer
        P5-E agent 任务卡渲染器；缺省 P5-C ``render_task_card``（失败退 instrument 回退）。
    tools
        P5-E 的 MCP 工具注册表索引（``{tool_id: ToolSpec}``），只用于解析 ``mcp_name``。
    stop_policy
        P5-B 的停判注入（``stop_policy(bb) -> {stop, action, reasons}``），原样透传。

    Returns
    -------
    ComposeResult
        即使 prompt 缺模板/渲染失败也**一定返回**（prompt 置空 + notes + 可选
        ``compose.prompt.missing``），不抛异常。``decision.blocked`` /
        ``execution.blocked`` / 组合理由都汇总在 ``result.blocked``。
    """
    if bb is None:
        raise TypeError("plan_next(bb) 需要 Blackboard，实际 None")
    notes: list[str] = []

    # ① 状态投影（P5-B 唯一真源；bb 非 Blackboard 时这里抛 TypeError）
    sig = D.signature(bb)

    # ② 任务注册表（惰性；坏掉只降级）
    tasks_mapping = tasks
    render_module = _load_render()
    if tasks_mapping is None:
        tasks_mapping, _tr_module, registry_note = _load_tasks()
        if registry_note:
            notes.append(registry_note)

    # ③ 路由（P5-B 决策表唯一真源）
    decision = D.next_task(bb, tasks=tasks_mapping, stop_policy=stop_policy)

    # ④ Decision.task → TaskSpec（执行/渲染需要 tools/instrument/executor）
    spec, spec_notes = _resolve_spec(decision, tasks_mapping)
    notes.extend(spec_notes)

    # ⑤ 只读视图：本轮 Decision → contracts.Action（blocked 已入契约）+ retry_hint/reasons
    view = _DecisionBlackboard(bb, decision)

    # ⑥ 执行契约（P5-E；不执行）
    card = card_renderer if card_renderer is not None else _card_renderer(render_module)
    try:
        execution = EX.plan_execution(view, spec, renderer=card, tasks=tasks_mapping, tools=tools)
    except EX.ExecutorError as exc:
        # 任务卡渲染器坏了不阻断执行契约：退回 instrument+command 回退文本
        if card is None:
            raise
        notes.append("card_renderer_fallback: %s" % exc)
        execution = EX.plan_execution(view, spec, renderer=None, tasks=tasks_mapping, tools=tools)

    # ⑦ 整轮 prompt（P5-C；渲染失败降级为空串，不抛）
    prompt, prompt_key, prompt_source, render_error = _render_prompt(
        view, spec, renderer, render_module
    )
    if render_error:
        notes.append("prompt_unavailable: %s" % render_error)

    # ⑧ 组合层自己的阻塞项：只有 agent 类 task 缺 prompt 才算真阻塞
    problems: list[ComposeProblem] = []
    if not prompt.strip() and getattr(execution, "kind", "") == EX.KIND_AGENT:
        problems.append(
            ComposeProblem(
                rule_id=RULE_PROMPT_MISSING,
                message="executor=agent 但整轮 prompt 为空（缺模板或渲染失败）",
                threshold="agent 类 task 的 prompt 非空",
                current="empty",
                how_to_satisfy=(
                    "补 Plugins/ops/prompts/{global.md,states/<key>.md,tasks/<task>.md}，"
                    "或注入 renderer=...；空 prompt 不许派给 agent"
                ),
                retryable=True,
            )
        )
        notes.append("blocked_by_compose=%s" % RULE_PROMPT_MISSING)

    # ⑨ 明确记录未接运行时的边界（影子流水线，供对账时识别）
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
