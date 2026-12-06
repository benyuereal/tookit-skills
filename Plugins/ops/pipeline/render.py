#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""render —— Prompt 三层组装 + 自动任务卡（P5-C，纯新增，**不接运行时**）。

设计真源：``docs/design/2026-12-06-pipeline-blackboard-design.md`` §5.1、
``docs/design/P5-TASK-PROMPTS.md`` §0/§4；验收：``docs/design/P5-PROMPT-SYSTEM.md``。

每轮 prompt 固定四层（组装顺序，总长 ≤100 行）：

    [1] 全局硬规则      ``Plugins/ops/prompts/global.md``                ≤20 行
    [2] 状态模板        ``Plugins/ops/prompts/states/<prompt_key>.md``   5 份 ≤40 行
    [3] 任务 instrument  ``TaskSpec.instrument``（P5-A loader 从
        ``Plugins/ops/prompts/tasks/<task>.md`` 的 front-matter 解析注入）
    [4] 自动任务卡       :func:`render_task_card`（Blackboard × TaskSpec）≤40 行

纪律（P5-C 边界）：

- **不 import engine**、不 print、不写文件；只读 ``global.md`` / ``states/*.md``。
  ``prompts/tasks/*.md`` 的 front-matter 由 P5-A loader 解析成 ``Instrument``，
  本模块不重复解析（只渲染 loader 注入的 ``TaskSpec.instrument``）；
- **不建 CardState**：``prompt_key`` 只是 Blackboard 派生值，优先级
  ``stop > blocked > has_champion > has_candidate > no_candidate``；
- 单一真源：``prompt_key`` 判定在 :mod:`pipeline.task_registry`（P5-A），本模块
  只做 mapping→对象的归一后委托，不复制优先级表；``PROMPT_KEYS`` 同源转发；
- 全部函数**纯函数**（同输入同输出、不读卡、不读账本），长度预算见
  :data:`MAX_PROMPT_LINES` / :data:`MAX_CARD_LINES`，超预算按优先级裁状态模板。
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from . import command as CMD
from . import producers as PROD
from . import task_registry as TR
from .contracts import ArtifactKind

#: prompt 总行数上限（设计 v2 §5.1）。
MAX_PROMPT_LINES = 100
#: 自动任务卡行数上限（设计 v2 §5.1）。
MAX_CARD_LINES = 40
#: ``global.md`` 行数上限。
MAX_GLOBAL_LINES = 20
#: 单份状态模板行数上限。
MAX_STATE_LINES = 40

#: prompt 资源根目录（``global.md`` / ``states/`` / ``tasks/``）。
PROMPTS_ROOT = TR.REPO_ROOT / "Plugins" / "ops" / "prompts"
#: 默认全局硬规则路径（可用 ``render_prompt(global_path=...)`` 覆盖）。
DEFAULT_GLOBAL_PATH = PROMPTS_ROOT / "global.md"
#: 状态模板目录（文件名 = ``prompt_key`` + ``.md``）。
STATES_ROOT = PROMPTS_ROOT / "states"
#: task prompt 目录（P5-A 拥有；本模块只读不写、不解析）。
TASKS_ROOT = PROMPTS_ROOT / "tasks"

#: 5 个生命周期 key（高 → 低）；= 状态模板文件名。与 P5-A 注册表同源。
PROMPT_KEYS: tuple[str, ...] = tuple(TR.PROMPT_KEYS)

#: 指引里出现即视为「教 agent 绕过门禁 / 造假」的禁止词（设计 v2 §5.1 + P5-A 超集）。
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "2>/dev/null",
    "OPS_GATE_PERF_EVIDENCE=off",
    "绕门",
    "绕过门",
    "绕过 gate",
    "跳过 gate",
    "忽略门禁",
)

#: TaskSpec.command / 文本里的 ``{name}`` 变量（只替换已知变量，未知原样保留）。
_VAR_RE = re.compile(r"\{([a-z][a-z0-9_]*)\}")

#: 任务卡里展示的阻塞问题条数上限（其余折叠成一行指针）。
_MAX_PROBLEMS = 3


# ---------------------------------------------------------------------------
# 小工具：兼容 Mapping / dataclass / Enum（Blackboard 与测试 mock 都走同一套读取）
# ---------------------------------------------------------------------------
def _field(obj: Any, name: str, default: Any = None) -> Any:
    """按名字取字段；同时接受 dataclass/对象属性与 Mapping 键。"""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _value(raw: Any) -> str:
    """Enum → ``value``，其余 → 去空白字符串；``None`` → ``""``。"""
    if raw is None:
        return ""
    return str(getattr(raw, "value", raw)).strip()


def _kind(raw: Any) -> str:
    """ArtifactKind / 字符串 → 小写 kind 值（``ROOFLINE_SNAPSHOT`` → ``roofline_snapshot``）。"""
    return _value(raw).lower()


def _as_object(value: Any) -> Any:
    """Mapping/序列 → 可属性访问对象（只为把 dict Blackboard 交给 P5-A 判定函数）。"""
    if isinstance(value, Mapping):
        return SimpleNamespace(**{_value(key): _as_object(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return [_as_object(item) for item in value]
    return value


def _items(raw: Any) -> list[Any]:
    """把 ``None`` / tuple / list 统一成 list（不引入迭代器语义）。"""
    if not raw:
        return []
    return list(raw)


# ---------------------------------------------------------------------------
# prompt_key：Blackboard 派生（不建 CardState）
# ---------------------------------------------------------------------------
def prompt_key(bb: Any) -> str:
    """按 Blackboard 事实推导 prompt 状态 key（**不建 CardState**）。

    优先级（高 → 低，业主 2026-12-06 裁决）::

        stop > blocked > has_champion > has_candidate > no_candidate

    判定逻辑的**单一真源**是 :func:`pipeline.task_registry.prompt_key`（P5-A）；
    本函数只把 Mapping 形态的 Blackboard 归一成属性对象后委托，便于测试/影子
    渲染直接喂 dict，同时避免两条优先级表分叉。

    事实来源（Blackboard 现有字段，不新增状态）：

    - ``stop``：``bb.stop.should_stop``（或 ``stop.action == "finish"``）；
    - ``blocked``：``bb.next_action.blocked`` 非空 / ``stop.action|reason == "blocked"``
      / ``next_action.kind == ActionKind.BLOCKED``；
    - ``has_champion``：``bb.best is not None``；
    - ``has_candidate``：存在 status ∈ {todo, doing} 的候选；
    - ``no_candidate``：其余。

    返回值即 :data:`PROMPT_KEYS` 之一（= ``prompts/states/<key>.md`` 的文件名）。
    """
    return TR.prompt_key(_as_object(bb))


# ---------------------------------------------------------------------------
# 文件读取（只读；行数上限硬约束）
# ---------------------------------------------------------------------------
def _read_lines(path: Path) -> list[str]:
    """读文本文件为行列表（统一换行、去行尾空白）；缺失时抛带路径的 FileNotFoundError。"""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError("prompt 文件缺失：%s" % path) from exc
    return [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]


def _compact_lines(lines: list[str], max_lines: int) -> list[str]:
    """去首尾空行 + 折叠连续空行；超过 ``max_lines`` 时截断并留可见标记。"""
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
    """读一份 prompt md 并压到行数预算内；缺文件是硬错误（不静默）。"""
    try:
        return _compact_lines(_read_lines(Path(path)), max_lines)
    except FileNotFoundError as exc:
        raise FileNotFoundError("%s 缺失：%s" % (what, path)) from exc


# ---------------------------------------------------------------------------
# Blackboard / TaskSpec 读取（全部 duck-typed；本模块不 import engine）
# ---------------------------------------------------------------------------
def _evidence_kinds(bb: Any) -> set[str]:
    """Blackboard.evidence 里已有的产物 kind 集合（键为 ArtifactKind 或字符串）。"""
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
    """``TaskSpec.external_inputs``（task.md/reference 等外部材料；不参与 evidence 校验）。

    FIX1（P5-F 报告 S3）：card 的 upstream 为空、材料是 ``task.md``/``reference``，
    任务卡要把「上游」这一行仍然讲清楚，不能让 agent 以为没有入口条件。
    """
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
    """产出某 upstream kind 的 required 工具（``collects`` 对齐）；找不到返回空串。"""
    for binding in _tool_bindings(task_spec):
        if _kind(_field(binding, "collects", "")) == kind:
            return _value(_field(binding, "tool", ""))
    return ""


def _blocked_problems(bb: Any) -> list[dict[str, str]]:
    """``bb.next_action.blocked`` 的**五字段**投影（FIX4 P0-2：与 P4-C 同契约）。

    FIX1 + FIX4 合并后的语义：``blocked`` 已是 :class:`contracts.Action` 的契约
    字段（由 ``decision.Decision.to_action()`` 填充；FIX1/P5-F S2），元素是
    :class:`contracts.GateProblem`（FIX4/P4-C 五字段：rule_id/threshold/current/
    how_to_satisfy/retry_hint）。本函数按字段名读取，不 import decision/executor
    （render 保持只依赖 task_registry 的鸭子类型纪律），不猜、不补阈值——没有的
    字段渲染成空串，由任务卡决定是否展示。
    """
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
    """本轮 Decision.blocked 的 rule_id 集合（判「upstream 是否真缺」用）。"""
    return {problem["rule_id"] for problem in _blocked_problems(bb)}


def _action_is_blocked(bb: Any) -> bool:
    """``next_action`` 是否被标 blocked（有明细，或 ``kind=blocked`` 的旧形态；FIX1）。

    旧形态（引擎既有 Action 只有 ``kind=blocked``、没有明细）也要显示「被阻塞」，
    不许退化成「无 blocked」。
    """
    action = _field(bb, "next_action", None)
    if _items(_field(action, "blocked", None)):
        return True
    return _value(_field(action, "kind", "")).lower() == "blocked"


def _command_vars(bb: Any, task_spec: Any) -> dict[str, str]:
    """命令模板可用变量（FIX1 的公开助手；**唯一口径**在 ``pipeline.command``）。

    FIX1 原实现在 render 里自算 card/shape/tag；FIX4 统一到
    :func:`pipeline.command.command_vars`（card=绝对路径、tag 不拿历史冠军顶）。
    保留本函数名只为老调用方/测试兼容，内容委托，不给第二份判据。
    """
    return CMD.command_vars(bb, task_spec)


def _render_command(command: str, bb: Any, task_spec: Any) -> str:
    """渲染命令模板（FIX1 命令变量渲染 + FIX4 单源：`pipeline.command`）。

    历史缺陷：旧实现把 ``<card>`` 换成**卡名**、``<tag>`` 换成历史冠军 tag，与
    decision 的绝对路径不一致。现在唯一口径见 :func:`pipeline.command.render_command`
    （card=绝对路径，运行期占位保留）；空模板返回原提示语（FIX1 行为保留）。
    """
    text = _value(command)
    if not text:
        return "（TaskSpec.command 为空；用 `loop.py next --json` 取命令）"
    return CMD.render_command(text, bb, task_spec)


def _render_retry_hint(bb: Any, task_spec: Any) -> str:
    """重试提示：优先用 Decision.retry_hint；否则从 Fallback + retryable 派生。"""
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
    """渲染命令模板（FIX4 P1-1：与 decision/executor 共用 ``pipeline.command``）。

    历史缺陷：本函数把 ``<card>`` 换成**卡名**、把 ``<tag>`` 换成历史冠军 tag，
    而 decision 换成**绝对路径** → 同一任务两份命令。现在唯一口径见
    :func:`pipeline.command.render_command`（card=绝对路径，运行期占位保留）。
    """
    return CMD.render_command(command, bb, task_spec)


# ---------------------------------------------------------------------------
# 自动任务卡（≤40 行）
# ---------------------------------------------------------------------------
def _fit_card(lines: list[str]) -> list[str]:
    """任务卡行数上限硬约束（超出截断并留标记）。"""
    if len(lines) <= MAX_CARD_LINES:
        return lines
    fitted = lines[: MAX_CARD_LINES - 1]
    fitted.append("…（任务卡超过 %d 行上限，已截断）" % MAX_CARD_LINES)
    return fitted


def render_task_card(bb: Any, task_spec: Any) -> str:
    """:class:`Blackboard` × ``TaskSpec`` → 自动任务卡（≤:data:`MAX_CARD_LINES` 行）。

    固定字段（设计 v2 §5.1）：``task_type / phase / upstream 缺口(rule_id) /
    downstream / tools(required) / gate 阈值 / command / retry_hint``；若有
    ``Decision.blocked``（FIX1 起进入契约 ``contracts.Action.blocked``），逐条给出
    rule_id / threshold / current / how_to_satisfy；``upstream`` 为空时展示
    ``TaskSpec.external_inputs``（card：task.md/reference），上游行不缺失。

    纯函数：只读入参，不读文件、不读卡、不 print、不写。
    """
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
        """该 upstream 是否**真缺**（FIX4 P0-1：外部输入/签名已满足的不算缺口）。

        有本轮 Decision（组合层视图）时以它的 blocked[] 为准（渲染与决策同源）；
        没有 Decision 的裸 Blackboard（老调用方/单测）退回「evidence 存在性」判。
        """
        if kind in evidence:
            return False
        artifact = ArtifactKind.parse(kind)
        if PROD.is_external(artifact):
            return False
        if has_decision:
            predicate = PROD.ARTIFACT_PREDICATE.get(artifact)
            if predicate is not None and ("upstream." + predicate) not in blocked_rules:
                # decision 没报这个 upstream ⇒ 签名事实已满足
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
        # card：不消费已入库 artifact，入口材料是外部输入（不参与 evidence 校验）。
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
        # 旧形态：next_action.kind=blocked 但没带明细（引擎既有 Action）——
        # 也要显示"被阻塞"，不许退化成"无 blocked"。
        lines.append("阻塞：next_action 标 blocked 但没有明细（见 `loop.py next --json` 的 reason）")
    else:
        lines.append("gate 阈值：无 blocked 时以 gate 判定为准；判据从 `loop.py next --json` 读")

    lines.append("命令：%s" % _render_command(_value(_field(task_spec, "command", "")), bb, task_spec))
    lines.append("重试：%s" % _render_retry_hint(bb, task_spec))
    return "\n".join(_fit_card(lines))


# ---------------------------------------------------------------------------
# instrument 渲染（来自 P5-A loader 注入的 TaskSpec.instrument）
# ---------------------------------------------------------------------------
def _instrument_lines(task_spec: Any) -> list[str]:
    """把 loader 解析好的 Instrument 压成 ≤12 行（列表项单行 join，不重复正文）。"""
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


# ---------------------------------------------------------------------------
# 三层组装
# ---------------------------------------------------------------------------
def _assemble(blocks: list[list[str]], limit: int, *, trimmable: tuple[int, ...]) -> str:
    """用空行连接各块，并把总行数压到 ``limit`` 以内。

    ``trimmable`` 是允许裁剪的块下标（按顺序：状态模板 → instrument）。设计 v2 §5.1
    要求「超出时先删状态模板的重复纪律」，任务卡与全局硬规则不裁。
    """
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
    """组装一轮 prompt（global + state + instrument + 任务卡，≤:data:`MAX_PROMPT_LINES` 行）。

    参数
    ----
    bb
        :class:`pipeline.blackboard.Blackboard`（或同形 Mapping / 对象；只读）。
    task_spec
        P5-A loader 注入 instrument 的 ``TaskSpec``（或同形对象）。
    global_path
        覆盖 ``global.md`` 路径（默认 ``Plugins/ops/prompts/global.md``）。
    include_instrument
        是否包含第 3 层 task instrument（默认 ``True``）。
    prompts_root
        覆盖 prompt 资源根（测试/影子渲染用；默认 :data:`PROMPTS_ROOT`）。

    只读 ``global.md`` 与 ``states/<prompt_key>.md``；不 import engine、不写文件、
    不 print。总行数超预算时按设计「先删状态模板的重复纪律」裁状态模板。
    """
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
