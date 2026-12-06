#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""task_registry —— 12 条 TaskSpec 的 **loader**（P5-A，纯新增，不接运行时）。

## 职责划分（业主 2026-12-06 rev6：契约与 prompt 按职责分目录）

| 文件 | 职责 | 内容 |
|---|---|---|
| ``Plugins/ops/tasks/<task>/task.py`` | **机器契约** | ``SPEC = TaskSpec(...)``：task_type/phase/purpose/upstream/downstream/tools/gate/hook_gates/command/executor/fallback/retryable；**不写 prompt 正文、不写 instrument**；禁止 run/execute/I-O/副作用 |
| ``Plugins/ops/prompts/tasks/<task>.md`` | **prompt + instrument 文本** | YAML front-matter 六字段（objective/steps/acceptance/prohibited/output_contract）+ 正文（动作指南/示例/反模式） |
| 本文件 ``pipeline/task_registry.py`` | **loader** | import 12 个 task.py 取 SPEC → 读对应 prompt.md → front-matter 解析为 ``Instrument`` → 注入 ``instrument`` + ``prompt_addendum`` → 严格校验 + 缓存 |

- 本模块只做加载/校验/查询：**不** import engine、**不**读卡/账本、**不**改
  loop/nextstep/persist/hooks、**不**接 CLI（stage 机已删除，见
  ``docs/design/DELSTAGE.md``）。
- **严格校验、一次报全、不静默**：缺目录 / SPEC 非法 / 缺字段 / prompt 文件缺失 /
  front-matter 不全 / 正文为空 → 抛 :class:`TaskRegistryError`，不返回半张表。
- **缓存**：同一 (tasks_root, prompts_root) 的第二次 ``load_all()`` 返回同一对象。
- 执行不在 task.py：统一 P5-B 的 executor（validate upstream/gate → render
  prompt+instrument+command → dispatch agent/mcp/auto → 记录 artifacts）。

## 过渡期映射（业主裁决 Q1–Q6，P5-C 换 task gate）

- ``gate`` 暂用现有 ``s0..s6`` gate id（谓词在 ``pipeline/gates.py::GATES``）；
- ``hook_gates`` 按 gate 从 ``pipeline.gates.HOOK_GATE_HINTS`` 原样复制；
  loader/``validate()`` 都按这两张表 fail-closed 校验（单一来源，不手抄）；
- ``upstream/downstream`` 只用现有 ``contracts.ArtifactKind``（不新增）；无精确
  对应物的按 ``docs/design/P5-TASK-MODEL.md`` 的 TODO 用最接近值
  （claim 结果 / promote 的 claim PASS → ``VERDICT``；deliver 的 report.md 未建模）；
- ``prompt_addendum`` 路径 = ``Plugins/ops/prompts/tasks/<task_type>.md``（派生值）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from . import contracts as C
from . import gates as G

#: 注册表版本（进报告/快照，便于对账）。
POLICY_ID = "P5-A/task-registry-v0"

#: 仓库根（按 `.git` 定位，与 engine/_loader.py 同法）。
REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
#: 机器契约目录（12 个 task 目录）。
TASKS_ROOT = REPO_ROOT / "Plugins" / "ops" / "tasks"
#: prompt/instrument 文本目录（12 份 <task>.md）。
PROMPTS_ROOT = REPO_ROOT / "Plugins" / "ops" / "prompts" / "tasks"

#: task 目录里唯一允许的文件（prompt 正文按职责在 prompts/tasks/）。
TASK_FILE = "task.py"
#: prompt 文件后缀与 front-matter 六字段（顺序即最小示例顺序）。
PROMPT_SUFFIX = ".md"
INSTRUMENT_FIELDS = (
    "objective",
    "steps",
    "acceptance",
    "prohibited",
    "output_contract",
)
#: prompt 文件里出现即拒绝的硬规则（设计 v2 §5.1「禁止 2>/dev/null」等）。
FORBIDDEN_PROMPT_TOKENS = ("2>/dev/null", "OPS_GATE_PERF_EVIDENCE=off")

#: prompt 的 5 个状态 key（= ``Plugins/ops/prompts/states/*.md`` 的文件名）。
PROMPT_KEYS = ("stop", "blocked", "has_champion", "has_candidate", "no_candidate")

#: 视为「还有可做候选」的候选状态（与 blackboard.CANDIDATE_STATUSES 对齐）。
PENDING_CANDIDATE_STATUSES = ("todo", "doing")

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")            # 工具 id / task_type
_GATE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")         # gate id（沿用 contracts 口径）
_HOOK_RE = re.compile(r"^_[a-z][a-z0-9_]*$")         # hooks/ops_gate.py 函数名
_PROMPT_PATH_RE = re.compile(
    r"^Plugins/ops/prompts/tasks/[a-z][a-z0-9_]*\.md$"
)


class TaskType(str, Enum):
    """12 类动作的规范名。**顺序 = nextstep.TASK_TYPES 的顺序**（测试锁）。"""

    CARD = "card"
    ANALYZE = "analyze"
    DIRECTION = "direction"
    IMPLEMENT = "implement"
    AB_TEST = "ab_test"
    ABLATE = "ablate"
    ISA = "isa"
    PAIRED = "paired"
    CLAIM = "claim"
    PROMOTE = "promote"
    DELIVER = "deliver"
    SEDIMENT = "sediment"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "TaskType") -> "TaskType":
        return C.enum_parse(cls, raw, where)


class Phase(str, Enum):
    """7 个**展示标签**（不再是 StageId；不做契约、不参与门禁）。

    ``SELECT_PLAN`` 保留但当前无 task 使用（旧 S3 select/plan 已并入 implement；
    TODO P5-B/C：要么给 implement 拆出 select_plan 子标签，要么删除该值）。
    """

    INTAKE = "intake"
    PROFILE = "profile"
    ROUTE = "route"
    SELECT_PLAN = "select_plan"
    IMPLEMENT = "implement"
    VERIFY = "verify"
    SEDIMENT = "sediment"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "Phase") -> "Phase":
        return C.enum_parse(cls, raw, where)


class Executor(str, Enum):
    """P5-B executor 的派发方式（P5-A 先为每个 task 给默认值，不执行）。

    - ``AUTO``：由 executor 自动跑 command（脚本/CLI 类动作，如 loop.py run）；
    - ``AGENT``：把 instrument/命令交给 agent 自己执行（写实现、改 candidates 等）；
    - ``MCP``：经 MCP 工具执行（isa_probe / distill_knowledge）。
    """

    AUTO = "auto"
    AGENT = "agent"
    MCP = "mcp"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "Executor") -> "Executor":
        return C.enum_parse(cls, raw, where)


def prompt_addendum_path(task_type: TaskType | str) -> str:
    """task → prompt/instrument 文件路径（仓库相对；executor 读取正文）。"""
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return "Plugins/ops/prompts/tasks/%s%s" % (tt.value, PROMPT_SUFFIX)


# ---------------------------------------------------------------------------
# Instrument：当前 task 期间给 agent 的执行说明书（loader 从 front-matter 解析）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Instrument:
    """一个 task 的「说明书」：目标 / 步骤 / 验收 / 禁止 / 输出契约。

    它不是状态模板（那由 ``prompt_key`` 选），也不是运行时任务卡（P5-B 渲染）。
    写作规范（设计 v2 §5.2）：objective 可判定；steps 3–6 条含命令/工具顺序；
    acceptance 对应 downstream+gate；prohibited 至少覆盖绕门/造假/跳过 gate。
    """

    objective: str
    steps: tuple[str, ...]
    acceptance: tuple[str, ...]
    prohibited: tuple[str, ...]
    output_contract: str

    def __post_init__(self) -> None:
        for name in ("steps", "acceptance", "prohibited"):
            value = getattr(self, name)
            if isinstance(value, str):
                object.__setattr__(self, name, (value,))
            elif isinstance(value, (list, tuple)):
                object.__setattr__(self, name, tuple(value))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not C.is_filled(self.objective):
            problems.append("objective 不能为空（一句话目标）")
        elif not C.is_single_line(self.objective):
            problems.append("objective 必须单行")
        elif len(self.objective) > 120:
            problems.append("objective 过长（>120 字；细节放 steps）")
        if not (3 <= len(self.steps) <= 6):
            problems.append("steps 必须是 3–6 条（执行说明书要求）")
        for label in ("steps", "acceptance", "prohibited"):
            values = getattr(self, label)
            for index, item in enumerate(values):
                if not C.is_filled(item):
                    problems.append("%s[%d] 不能为空" % (label, index))
                elif not C.is_single_line(item):
                    problems.append("%s[%d] 必须单行" % (label, index))
        if not self.acceptance:
            problems.append("acceptance 不能为空（对应 downstream + gate）")
        if not self.prohibited:
            problems.append("prohibited 不能为空（至少写绕门/造假/跳过 gate）")
        if not C.is_filled(self.output_contract):
            problems.append("output_contract 不能为空")
        elif not C.is_single_line(self.output_contract):
            problems.append("output_contract 必须单行")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "steps": list(self.steps),
            "acceptance": list(self.acceptance),
            "prohibited": list(self.prohibited),
            "output_contract": self.output_contract,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Instrument":
        where = "Instrument"
        data = C.check_mapping(raw, where)
        C.expect_keys(data, where, INSTRUMENT_FIELDS)
        return cls(
            objective=C.as_str(data["objective"], where + ".objective"),
            steps=C.as_str_list(data["steps"], where + ".steps"),
            acceptance=C.as_str_list(data["acceptance"], where + ".acceptance"),
            prohibited=C.as_str_list(data["prohibited"], where + ".prohibited"),
            output_contract=C.as_str(data["output_contract"], where + ".output_contract"),
        )


# ---------------------------------------------------------------------------
# ToolBinding：本 task 该用的工具 + 它承诺产出的 artifact
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolBinding:
    """一条工具绑定（设计 v2 §3.3）。

    ``collects`` 必须等于 ``tools/registry.py::ToolSpec.collects``；registry 里
    ``collects="none"`` 的工具（card_doctor/explore/... 不产 artifact）映射为 ``None``。
    """

    tool: str
    collects: C.ArtifactKind | None = None
    required: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.collects, str):
            object.__setattr__(
                self, "collects", C.ArtifactKind.parse(self.collects, where="ToolBinding.collects")
            )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not C.is_filled(self.tool) or not _ID_RE.match(self.tool):
            problems.append("tool 必须是合法工具 id：%r" % (self.tool,))
        if self.collects is not None and not isinstance(self.collects, C.ArtifactKind):
            problems.append("collects 必须是 ArtifactKind 或 None")
        if not isinstance(self.required, bool):
            problems.append("required 必须是布尔")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "collects": self.collects.value if self.collects is not None else None,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "ToolBinding":
        where = "ToolBinding"
        data = C.check_mapping(raw, where)
        C.expect_keys(data, where, ("tool",), ("collects", "required"))
        collects_raw = data.get("collects")
        return cls(
            tool=C.as_str(data["tool"], where + ".tool"),
            collects=(
                None
                if collects_raw is None
                else C.ArtifactKind.parse(collects_raw, where=where + ".collects")
            ),
            required=C.as_bool(data.get("required", True), where + ".required"),
        )


# ---------------------------------------------------------------------------
# TaskSpec：12 类动作的唯一契约（instrument / prompt_addendum 由 loader 注入）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSpec:
    """一个 task 的完整契约（设计 v2 §3.3；替代 v1 StageSpec 的运行时角色）。

    前 13 个字段是 ``tasks/<task>/task.py`` 里的**机器契约**；最后两个字段
    ``instrument`` / ``prompt_addendum`` 由 loader 从 ``prompts/tasks/<task>.md``
    解析注入（task.py 不写 prompt 正文，避免契约与文案混在一起）。

    ``external_inputs``（FIX1，P5-F 报告 S3）：不进入 ``bb.evidence`` 的**外部输入**
    （``task.md`` / ``reference`` 等）。设计附录 A 里 card 的 upstream 是「—」，
    即它不消费任何**已入库 artifact**，但需要 task.md/reference 这些外部材料；
    该字段只描述材料名，**不参与 evidence 校验**（executor 只校验 upstream）。
    """

    task_type: TaskType
    phase: Phase
    purpose: str
    upstream: tuple[C.ArtifactKind, ...]
    downstream: tuple[C.ArtifactKind, ...]
    tools: tuple[ToolBinding, ...]
    gate: str
    hook_gates: tuple[str, ...]
    command: str
    executor: Executor
    fallback: C.Fallback
    retryable: bool = True
    #: 不参与 evidence 校验的外部输入（task.md/reference 等）；upstream 为空时用它兜底说明。
    external_inputs: tuple[str, ...] = ()
    #: 由 loader 注入（task.py 里为 None）；P5-A 校验时要求非空。
    instrument: Instrument | None = None
    #: 由 loader 注入（= ``prompt_addendum_path(task_type)``）。
    prompt_addendum: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_type, TaskType):
            object.__setattr__(
                self, "task_type", TaskType.parse(self.task_type, where="TaskSpec.task_type")
            )
        if not isinstance(self.phase, Phase):
            object.__setattr__(self, "phase", Phase.parse(self.phase, where="TaskSpec.phase"))
        if not isinstance(self.executor, Executor):
            object.__setattr__(
                self, "executor", Executor.parse(self.executor, where="TaskSpec.executor")
            )
        for label in ("upstream", "downstream"):
            value = getattr(self, label)
            if isinstance(value, (list, tuple)):
                object.__setattr__(
                    self, label,
                    tuple(
                        member if isinstance(member, C.ArtifactKind)
                        else C.ArtifactKind.parse(member, where="TaskSpec." + label)
                        for member in value
                    ),
                )
        if isinstance(self.tools, (list, tuple)):
            object.__setattr__(
                self, "tools",
                tuple(
                    member if isinstance(member, ToolBinding) else ToolBinding.from_dict(member)
                    for member in self.tools
                ),
            )
        if isinstance(self.hook_gates, (list, tuple)):
            object.__setattr__(self, "hook_gates", tuple(self.hook_gates))
        if isinstance(self.external_inputs, (list, tuple)):
            object.__setattr__(self, "external_inputs", tuple(self.external_inputs))
        if not isinstance(self.fallback, C.Fallback):
            object.__setattr__(self, "fallback", C.Fallback.from_dict(self.fallback))
        if not isinstance(self.instrument, (Instrument, type(None))):
            object.__setattr__(self, "instrument", Instrument.from_dict(self.instrument))

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.task_type, TaskType):
            problems.append("task_type 必须是 TaskType")
        if not isinstance(self.phase, Phase):
            problems.append("phase 必须是 Phase")
        if not isinstance(self.executor, Executor):
            problems.append("executor 必须是 Executor（auto/agent/mcp）")
        if not C.is_filled(self.purpose):
            problems.append("purpose 不能为空（一句话职责）")
        elif not C.is_single_line(self.purpose):
            problems.append("purpose 必须单行")
        elif len(self.purpose) > 120:
            problems.append("purpose 过长（>120 字）")
        for label in ("upstream", "downstream"):
            values = getattr(self, label)
            if not values:
                # FIX1：upstream 允许为空，但必须声明 external_inputs 兜底
                # （card 的 upstream=「—」，外部输入是 task.md/reference）。
                if label == "upstream" and self.external_inputs:
                    continue
                problems.append("%s 不能为空（缺证据不许做 / 做完必须有产物）" % label)
            elif len(set(values)) != len(values):
                problems.append("%s 有重复 artifact" % label)
            for index, kind in enumerate(values):
                if not isinstance(kind, C.ArtifactKind):
                    problems.append("%s[%d] 必须是 ArtifactKind" % (label, index))
        if not isinstance(self.external_inputs, tuple):
            problems.append("external_inputs 必须是字符串元组")
        else:
            for index, item in enumerate(self.external_inputs):
                if not isinstance(item, str) or not item.strip():
                    problems.append("external_inputs[%d] 必须是非空字符串" % index)
                elif not C.is_single_line(item):
                    problems.append("external_inputs[%d] 必须单行" % index)
            if len(set(self.external_inputs)) != len(self.external_inputs):
                problems.append("external_inputs 有重复项")
        if not self.tools:
            problems.append("tools 不能为空（至少一条工具绑定）")
        elif len({binding.tool for binding in self.tools}) != len(self.tools):
            problems.append("tools 有重复工具")
        for index, binding in enumerate(self.tools):
            if not isinstance(binding, ToolBinding):
                problems.append("tools[%d] 必须是 ToolBinding" % index)
            else:
                problems.extend("tools[%d].%s" % (index, item) for item in binding.validate())
        if not C.is_filled(self.gate):
            problems.append("gate 不能为空（出口硬门 id）")
        elif not _GATE_RE.match(self.gate):
            problems.append("gate 必须是 gate id：%r" % (self.gate,))
        if not self.hook_gates:
            problems.append("hook_gates 不能为空（至少要指到真 hook 门）")
        elif len(set(self.hook_gates)) != len(self.hook_gates):
            problems.append("hook_gates 有重复项")
        for index, name in enumerate(self.hook_gates):
            if not C.is_filled(name) or not _HOOK_RE.match(name):
                problems.append("hook_gates[%d] 必须是 hook 门函数名：%r" % (index, name))
        if not C.is_filled(self.command):
            problems.append("command 不能为空（可复制的命令模板）")
        elif not C.is_single_line(self.command):
            problems.append("command 必须单行")
        expected_prompt = prompt_addendum_path(self.task_type)
        if not isinstance(self.instrument, Instrument):
            problems.append(
                "instrument 必须由 loader 从 %s 注入（task.py 不写 prompt 正文）"
                % expected_prompt
            )
        else:
            problems.extend("instrument." + item for item in self.instrument.validate())
        if not C.is_filled(self.prompt_addendum):
            problems.append("prompt_addendum 不能为空（由 loader 注入）")
        elif not _PROMPT_PATH_RE.match(self.prompt_addendum):
            problems.append(
                "prompt_addendum 必须是 Plugins/ops/prompts/tasks/<task_type>.md：%r"
                % (self.prompt_addendum,)
            )
        elif self.prompt_addendum != expected_prompt:
            problems.append(
                "prompt_addendum 与 task_type 不一致：%r != %r"
                % (self.prompt_addendum, expected_prompt)
            )
        if not isinstance(self.fallback, C.Fallback):
            problems.append("fallback 必须是 contracts.Fallback")
        else:
            problems.extend("fallback." + item for item in self.fallback.validate())
        if not isinstance(self.retryable, bool):
            problems.append("retryable 必须是布尔")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type.value,
            "phase": self.phase.value,
            "purpose": self.purpose,
            "upstream": [kind.value for kind in self.upstream],
            "downstream": [kind.value for kind in self.downstream],
            "tools": [binding.to_dict() for binding in self.tools],
            "gate": self.gate,
            "hook_gates": list(self.hook_gates),
            "command": self.command,
            "executor": self.executor.value,
            "instrument": (
                self.instrument.to_dict() if isinstance(self.instrument, Instrument) else None
            ),
            "prompt_addendum": self.prompt_addendum,
            "fallback": self.fallback.to_dict(),
            "retryable": self.retryable,
            "external_inputs": list(self.external_inputs),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "TaskSpec":
        where = "TaskSpec"
        data = C.check_mapping(raw, where)
        C.expect_keys(
            data, where,
            ("task_type", "phase", "purpose", "upstream", "downstream", "tools",
             "gate", "hook_gates", "command", "executor", "fallback"),
            ("retryable", "instrument", "prompt_addendum", "external_inputs"),
        )
        upstream = C.as_enum_list(data["upstream"], C.ArtifactKind, where + ".upstream")
        downstream = C.as_enum_list(data["downstream"], C.ArtifactKind, where + ".downstream")
        raw_tools = data["tools"]
        if not isinstance(raw_tools, (list, tuple)):
            raise C.contract_fail(where + ".tools", "期望 JSON array")
        instrument_raw = data.get("instrument")
        prompt_raw = data.get("prompt_addendum")
        return cls(
            task_type=TaskType.parse(data["task_type"], where=where + ".task_type"),
            phase=Phase.parse(data["phase"], where=where + ".phase"),
            purpose=C.as_str(data["purpose"], where + ".purpose"),
            upstream=tuple(upstream),
            downstream=tuple(downstream),
            tools=tuple(ToolBinding.from_dict(item) for item in raw_tools),
            gate=C.as_str(data["gate"], where + ".gate"),
            hook_gates=C.as_str_list(data["hook_gates"], where + ".hook_gates"),
            command=C.as_str(data["command"], where + ".command"),
            executor=Executor.parse(data["executor"], where=where + ".executor"),
            fallback=C.Fallback.from_dict(data["fallback"]),
            retryable=C.as_bool(data.get("retryable", True), where + ".retryable"),
            external_inputs=C.as_str_list(
                data.get("external_inputs", []), where + ".external_inputs"
            ),
            instrument=(
                None if instrument_raw is None else Instrument.from_dict(instrument_raw)
            ),
            prompt_addendum=(
                None if prompt_raw is None else C.as_str(prompt_raw, where + ".prompt_addendum")
            ),
        )


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------
class TaskRegistryError(ValueError):
    """注册表加载/校验失败：一次列出全部问题，不做部分加载（不静默）。"""


_CACHE: dict[str, dict[TaskType, TaskSpec]] = {}


def _gate_binding_problems(spec: TaskSpec, where: str = "") -> list[str]:
    """gate/hook_gates 的**单一来源**校验（真源 = ``pipeline.gates``）。

    - gate id 必须在 ``gates.GATES`` 且谓词可调用；
    - ``hook_gates`` 必须逐字等于 ``gates.HOOK_GATE_HINTS[gate]``（不手抄）。

    供 loader（import 期 fail-closed）与 :func:`validate` 共用。stage 机删除后
    gate 判定层只在这里解析（见 ``docs/design/DELSTAGE.md``）。
    """
    label = where or "TASKS[%r]" % getattr(spec.task_type, "value", "?")
    problems: list[str] = []
    if spec.gate not in G.GATES:
        problems.append("%s.gate=%r 不在 pipeline.gates.GATES" % (label, spec.gate))
    elif not callable(G.GATES[spec.gate]):
        problems.append("%s.gate=%r 的谓词不可调用" % (label, spec.gate))
    hints = G.HOOK_GATE_HINTS.get(spec.gate)
    if not hints:
        problems.append("%s.gate=%r 在 HOOK_GATE_HINTS 里没有真门映射" % (label, spec.gate))
    elif tuple(spec.hook_gates) != tuple(hints):
        problems.append(
            "%s.hook_gates 与 HOOK_GATE_HINTS[%r] 漂移：%r != %r"
            % (label, spec.gate, tuple(spec.hook_gates), tuple(hints))
        )
    return problems


def _module_key(path: Path) -> str:
    """task.py 的 importlib 模块名（按绝对路径 sha1，避免同名目录互撞）。"""
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return "_p5a_task_%s" % digest


def _import_task_module(path: Path):
    """导入一个 ``task.py``（缓存 ``sys.modules``；失败清理缓存，便于修好后重试）。"""
    key = _module_key(path)
    cached = sys.modules.get(key)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(key, str(path))
    if spec is None or spec.loader is None:
        raise TaskRegistryError("无法为 %s 创建 import spec" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException as exc:                        # noqa: BLE001
        sys.modules.pop(key, None)
        raise TaskRegistryError(
            "%s 导入失败（task.py 只许声明；禁止 import 副作用）：%s: %s"
            % (path, type(exc).__name__, exc)
        ) from exc
    return module


# ---------------------------------------------------------------------------
# prompt 文件：YAML front-matter（6 字段）+ 正文
# ---------------------------------------------------------------------------
def _yaml_load(text: str, where: str):
    try:
        import yaml  # noqa: PLC0415  延迟导入：只有加载 prompt 才需要
    except ImportError as exc:                           # pragma: no cover
        raise TaskRegistryError(
            "缺 PyYAML，无法解析 %s 的 front-matter（环境依赖，不允许静默跳过）" % where
        ) from exc
    try:
        return yaml.safe_load(text)
    except Exception as exc:                             # noqa: BLE001
        raise TaskRegistryError("%s 的 YAML 解析失败：%s: %s" % (where, type(exc).__name__, exc)) from exc


def parse_prompt_text(text: str, where: str) -> tuple[Instrument, str]:
    """把 prompt 文件文本解析成 ``(Instrument, body)``；不合法直接抛错（不静默）。

    格式（严格）：

        ---
        objective: ...
        steps: [...]
        acceptance: [...]
        prohibited: [...]
        output_contract: ...
        ---
        <正文，非空>
    """
    if not text.strip():
        raise TaskRegistryError("%s：文件为空" % where)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        raise TaskRegistryError("%s：首行必须是 YAML front-matter 起始 '---'" % where)
    closing = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing = index
            break
    if closing is None:
        raise TaskRegistryError("%s：缺 front-matter 结束 '---'" % where)
    front_text = "\n".join(lines[1:closing])
    body = "\n".join(lines[closing + 1:]).strip()
    if not body:
        raise TaskRegistryError("%s：front-matter 之后的正文不能为空" % where)
    for token in FORBIDDEN_PROMPT_TOKENS:
        if token in normalized:
            raise TaskRegistryError("%s：出现禁止词 %r（设计 v2 §5.1 硬规则）" % (where, token))
    payload = _yaml_load(front_text, where)
    if not isinstance(payload, Mapping):
        raise TaskRegistryError("%s：front-matter 必须是 YAML mapping" % where)
    missing = [field for field in INSTRUMENT_FIELDS if field not in payload]
    extra = sorted(set(payload) - set(INSTRUMENT_FIELDS))
    problems = []
    if missing:
        problems.append("缺字段 %s" % ", ".join(missing))
    if extra:
        problems.append("多余字段 %s" % ", ".join(extra))
    if problems:
        raise TaskRegistryError("%s：front-matter %s" % (where, "；".join(problems)))
    instrument = Instrument(
        objective=payload["objective"],
        steps=payload["steps"],
        acceptance=payload["acceptance"],
        prohibited=payload["prohibited"],
        output_contract=payload["output_contract"],
    )
    problems = instrument.validate()
    if problems:
        raise TaskRegistryError("%s：instrument %s" % (where, "；".join(problems)))
    return instrument, body


def load_prompt(task_type: TaskType | str, prompts_root: Path | str | None = None) -> Instrument:
    """读取并解析某 task 的 ``prompts/tasks/<task>.md`` front-matter。"""
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    root = PROMPTS_ROOT if prompts_root is None else Path(prompts_root)
    path = root / (tt.value + PROMPT_SUFFIX)
    if not path.is_file():
        raise TaskRegistryError("缺 prompt 文件：%s" % path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaskRegistryError("读 prompt 文件失败：%s: %s" % (path, exc)) from exc
    return parse_prompt_text(text, str(path))[0]


# ---------------------------------------------------------------------------
# 扫描 + 严格构建
# ---------------------------------------------------------------------------
def _check_task_dir(directory: Path, problems: list[str]) -> None:
    """目录级严格校验：task.py 必需，且不允许放 prompt/其它文件（职责分目录）。"""
    name = directory.name
    files = {
        path.name for path in directory.iterdir()
        if path.is_file() and not path.name.startswith(".")
    }
    if TASK_FILE not in files:
        problems.append("%s/：缺 %s" % (name, TASK_FILE))
    for extra in sorted(files - {TASK_FILE}):
        problems.append(
            "%s/：多余文件 %s（机器契约目录只允许 %s；prompt 正文放 prompts/tasks/）"
            % (name, extra, TASK_FILE)
        )


def _load_task_spec(
    directory: Path,
    expected: TaskType,
    prompts_root: Path,
    problems: list[str],
):
    """导入 + 注入 + 校验一个 task；返回 TaskSpec 或 None（问题进 problems）。"""
    path = directory / TASK_FILE
    if not path.is_file():
        return None
    try:
        module = _import_task_module(path)
    except TaskRegistryError as exc:
        problems.append(str(exc))
        return None
    raw = getattr(module, "SPEC", None)
    if raw is None:
        problems.append("%s/%s：缺模块级 SPEC = TaskSpec(...)" % (directory.name, TASK_FILE))
        return None
    if not isinstance(raw, TaskSpec):
        problems.append(
            "%s/%s：SPEC 必须是 TaskSpec，实际 %s"
            % (directory.name, TASK_FILE, type(raw).__name__)
        )
        return None
    if raw.task_type is not expected:
        problems.append(
            "%s/%s：SPEC.task_type=%r 与目录名 %r 不一致"
            % (directory.name, TASK_FILE, raw.task_type.value, expected.value)
        )
        return None
    try:
        instrument = load_prompt(expected, prompts_root)
    except TaskRegistryError as exc:
        problems.append(str(exc))
        return None
    injected = TaskSpec(
        task_type=raw.task_type,
        phase=raw.phase,
        purpose=raw.purpose,
        upstream=raw.upstream,
        downstream=raw.downstream,
        tools=raw.tools,
        gate=raw.gate,
        hook_gates=raw.hook_gates,
        command=raw.command,
        executor=raw.executor,
        fallback=raw.fallback,
        retryable=raw.retryable,
        external_inputs=raw.external_inputs,
        instrument=instrument,
        prompt_addendum=prompt_addendum_path(expected),
    )
    for item in injected.validate():
        problems.append("%s/%s：SPEC.%s" % (directory.name, TASK_FILE, item))
    return injected


def _load_all_uncached(tasks_root: Path, prompts_root: Path) -> dict[TaskType, TaskSpec]:
    """扫描 tasks_root 下的 task 目录并严格构建注册表（不缓存）。"""
    if not tasks_root.is_dir():
        raise TaskRegistryError("tasks 目录不存在：%s" % tasks_root)
    if not prompts_root.is_dir():
        raise TaskRegistryError("prompts/tasks 目录不存在：%s" % prompts_root)
    problems: list[str] = []
    expected = {task_type.value: task_type for task_type in TaskType}
    entries = {
        path.name: path for path in tasks_root.iterdir()
        if path.is_dir() and not path.name.startswith(("_", ".", "__"))
    }
    for missing in sorted(set(expected) - set(entries)):
        problems.append("缺 task 目录：%s/" % missing)
    for extra in sorted(set(entries) - set(expected)):
        problems.append("未知 task 目录：%s/（合法值：%s）" % (extra, "/".join(expected)))
    for value in sorted(set(expected) - set(entries)):
        prompt = prompts_root / (value + PROMPT_SUFFIX)
        if not prompt.is_file():
            problems.append("缺 prompt 文件：%s" % prompt)
    tasks: dict[TaskType, TaskSpec] = {}
    for value, task_type in expected.items():
        directory = entries.get(value)
        if directory is None:
            continue
        _check_task_dir(directory, problems)
        spec = _load_task_spec(directory, task_type, prompts_root, problems)
        if spec is not None:
            problems.extend(
                _gate_binding_problems(spec, "%s/%s" % (directory.name, TASK_FILE))
            )
            tasks[task_type] = spec
    # 额外 prompt 文件也要报（12 份与 12 task 一一对应，不许留孤儿）
    for prompt in sorted(prompts_root.glob("*" + PROMPT_SUFFIX)):
        if prompt.stem not in expected:
            problems.append("孤儿 prompt 文件（无对应 task）：%s" % prompt)
    if list(tasks) != list(TaskType):
        problems.append(
            "TASKS 顺序/数量不符：%s" % [task_type.value for task_type in tasks]
        )
    if problems:
        raise TaskRegistryError(
            "task registry 加载失败（%d 个问题，未部分加载）：\n- %s"
            % (len(problems), "\n- ".join(problems))
        )
    return tasks


def load_all(
    tasks_root: Path | str | None = None,
    prompts_root: Path | str | None = None,
) -> dict[TaskType, TaskSpec]:
    """加载全部 TaskSpec（严格校验 + 缓存）。

    - 默认读仓库真实目录 ``TASKS_ROOT`` / ``PROMPTS_ROOT``；
    - 测试可用临时目录；同一 (tasks_root, prompts_root) 的第二次调用返回**同一对象**；
    - 任何问题一次性汇总后抛 :class:`TaskRegistryError`，不返回半张表。
    """
    tasks_path = TASKS_ROOT if tasks_root is None else Path(tasks_root)
    prompts_path = PROMPTS_ROOT if prompts_root is None else Path(prompts_root)
    key = "%s|%s" % (tasks_path.resolve(), prompts_path.resolve())
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    tasks = _load_all_uncached(tasks_path, prompts_path)
    _CACHE[key] = tasks
    return tasks


def load_task(
    task_type: TaskType | str,
    tasks_root: Path | str | None = None,
    prompts_root: Path | str | None = None,
) -> TaskSpec:
    """按 task_type 取一条 TaskSpec（loader 缓存的同一个对象）。"""
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return load_all(tasks_root, prompts_root)[tt]


def clear_cache(refresh: bool = True) -> None:
    """清空 loader 缓存，并把模块级 ``TASKS`` 同步到「默认 root 重新加载」的结果。

    ``refresh=False`` 只清缓存（测试临时 root 用，不动全局 TASKS）。
    """
    _CACHE.clear()
    if refresh:
        globals()["TASKS"] = load_all()


#: 12 条 TaskSpec（loader 构建；import 期严格校验，坏目录直接抛错不静默）。
TASKS: dict[TaskType, TaskSpec] = load_all()


# ---------------------------------------------------------------------------
# 查询辅助
# ---------------------------------------------------------------------------
def spec_for(task_type: TaskType | str) -> TaskSpec:
    """task → TaskSpec；未知值显式报错（不返回 None）。"""
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return TASKS[tt]


def phase_for(task_type: TaskType | str) -> Phase:
    """task → 展示用 Phase（仅报表/分组；不参与契约与门禁）。"""
    return spec_for(task_type).phase


def task_for_phase(phase: Phase | str) -> tuple[TaskType, ...]:
    """Phase 反查（一对多，按 TaskType 声明顺序）。

    ``SELECT_PLAN`` 当前未使用 → 返回空元组（TODO P5-B/C：给 implement 拆子标签或删值）。
    """
    p = phase if isinstance(phase, Phase) else Phase.parse(phase)
    return tuple(tt for tt in TaskType if TASKS[tt].phase is p)


# ---------------------------------------------------------------------------
# prompt_key：按 Blackboard 事实推导 prompt 状态（不建 CardState）
# ---------------------------------------------------------------------------
def _enum_value(value: Any) -> str:
    """枚举/字符串统一取字符串值（``ActionKind.BLOCKED`` → ``"blocked"``）。"""
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()


def _is_stopped(bb: Any) -> bool:
    """stop_policy 已判停：``stop.should_stop``（兼容 ``stop.action=finish``）。"""
    stop = getattr(bb, "stop", None)
    if stop is None:
        return False
    if bool(getattr(stop, "should_stop", False)):
        return True
    return _enum_value(getattr(stop, "action", "")) == "finish"


def _is_blocked(bb: Any) -> bool:
    """被门/上游缺失卡住：兼容 v2 的 ``Decision.blocked`` 与现状 ``StopState.action``。"""
    stop = getattr(bb, "stop", None)
    if stop is not None:
        if _enum_value(getattr(stop, "action", "")) == "blocked":
            return True
        if _enum_value(getattr(stop, "reason", "")) == "blocked":
            return True
    decision = getattr(bb, "next_action", None)
    if decision is not None:
        blocked = getattr(decision, "blocked", None)
        if blocked:
            return True
        if _enum_value(getattr(decision, "kind", "")) == "blocked":
            return True
    return False


def _has_champion(bb: Any) -> bool:
    return getattr(bb, "best", None) is not None


def _has_pending_candidate(bb: Any) -> bool:
    candidates = getattr(bb, "candidates", None) or ()
    return any(
        _enum_value(getattr(candidate, "status", "")) in PENDING_CANDIDATE_STATUSES
        for candidate in candidates
    )


def prompt_key(bb: Any) -> str:
    """按 Blackboard 事实推导 prompt 状态 key（**不建 CardState 枚举**）。

    优先级（高 → 低，业主 2026-12-06 裁决）：

        stop > blocked > has_champion > has_candidate > no_candidate

    事实来源（全部是 Blackboard 现有字段，不新增状态）：

    - ``stop``：``bb.stop.should_stop``（或 ``stop.action == "finish"``）；
    - ``blocked``：``Decision.blocked`` 非空 / ``stop.action|reason == "blocked"``
      / ``next_action.kind == ActionKind.BLOCKED``；
    - ``has_champion``：``bb.best is not None``；
    - ``has_candidate``：存在 status ∈ {todo, doing} 的候选；
    - ``no_candidate``：其余。

    返回值即 ``PROMPT_KEYS`` 之一（= ``prompts/states/<key>.md`` 文件名）。
    """
    if _is_stopped(bb):
        return "stop"
    if _is_blocked(bb):
        return "blocked"
    if _has_champion(bb):
        return "has_champion"
    if _has_pending_candidate(bb):
        return "has_candidate"
    return "no_candidate"


# ---------------------------------------------------------------------------
# 注册表级校验
# ---------------------------------------------------------------------------
def validate() -> list[str]:
    """整张注册表的问题清单（空 = 合法）；测试与未来 CI 用，不抛异常。"""
    problems: list[str] = []
    if len(TASKS) != len(TaskType):
        problems.append("TASKS 条目数 %d != TaskType 数 %d" % (len(TASKS), len(TaskType)))
    for task_type in TaskType:
        spec = TASKS.get(task_type)
        if spec is None:
            problems.append("TASKS 缺 %r" % task_type.value)
            continue
        if spec.task_type is not task_type:
            problems.append(
                "TASKS[%r] 的 task_type=%r 不一致"
                % (task_type.value, spec.task_type.value)
            )
        problems.extend(
            "TASKS[%r].%s" % (task_type.value, item) for item in spec.validate()
        )
        problems.extend(_gate_binding_problems(spec))
    return problems
