#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

POLICY_ID = "P5-A/task-registry-v0"

REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    Path(__file__).resolve().parents[3],
)
TASKS_ROOT = REPO_ROOT / "Plugins" / "ops" / "tasks"
PROMPTS_ROOT = REPO_ROOT / "Plugins" / "ops" / "prompts" / "tasks"

TASK_FILE = "task.py"
PROMPT_SUFFIX = ".md"
INSTRUMENT_FIELDS = (
    "objective",
    "steps",
    "acceptance",
    "prohibited",
    "output_contract",
)
FORBIDDEN_PROMPT_TOKENS = ("2>/dev/null", "OPS_GATE_PERF_EVIDENCE=off")

PROMPT_KEYS = ("stop", "blocked", "has_champion", "has_candidate", "no_candidate")

PENDING_CANDIDATE_STATUSES = ("todo", "doing")

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")            # 工具 id / task_type
_GATE_RE = re.compile(r"^[a-z][a-z0-9_.]*$")         # gate id（沿用 contracts 口径）
_HOOK_RE = re.compile(r"^_[a-z][a-z0-9_]*$")         # hooks/ops_gate.py 函数名
_PROMPT_PATH_RE = re.compile(
    r"^Plugins/ops/prompts/tasks/[a-z][a-z0-9_]*\.md$"
)

class TaskType(str, Enum):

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

    AUTO = "auto"
    AGENT = "agent"
    MCP = "mcp"

    @classmethod
    def parse(cls, raw: Any, *, where: str = "Executor") -> "Executor":
        return C.enum_parse(cls, raw, where)

def prompt_addendum_path(task_type: TaskType | str) -> str:
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return "Plugins/ops/prompts/tasks/%s%s" % (tt.value, PROMPT_SUFFIX)

@dataclass(frozen=True)
class Instrument:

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

@dataclass(frozen=True)
class ToolBinding:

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

@dataclass(frozen=True)
class TaskSpec:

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
    external_inputs: tuple[str, ...] = ()
    instrument: Instrument | None = None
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

class TaskRegistryError(ValueError):
    pass

_CACHE: dict[str, dict[TaskType, TaskSpec]] = {}

def _gate_binding_problems(spec: TaskSpec, where: str = "") -> list[str]:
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
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return "_p5a_task_%s" % digest

def _import_task_module(path: Path):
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

def _check_task_dir(directory: Path, problems: list[str]) -> None:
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
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return load_all(tasks_root, prompts_root)[tt]

def clear_cache(refresh: bool = True) -> None:
    _CACHE.clear()
    if refresh:
        globals()["TASKS"] = load_all()

TASKS: dict[TaskType, TaskSpec] = load_all()

def spec_for(task_type: TaskType | str) -> TaskSpec:
    tt = task_type if isinstance(task_type, TaskType) else TaskType.parse(task_type)
    return TASKS[tt]

def phase_for(task_type: TaskType | str) -> Phase:
    return spec_for(task_type).phase

def task_for_phase(phase: Phase | str) -> tuple[TaskType, ...]:
    p = phase if isinstance(phase, Phase) else Phase.parse(phase)
    return tuple(tt for tt in TaskType if TASKS[tt].phase is p)

def _enum_value(value: Any) -> str:
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw or "").strip().lower()

def _is_stopped(bb: Any) -> bool:
    stop = getattr(bb, "stop", None)
    if stop is None:
        return False
    if bool(getattr(stop, "should_stop", False)):
        return True
    return _enum_value(getattr(stop, "action", "")) == "finish"

def _is_blocked(bb: Any) -> bool:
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
    if _is_stopped(bb):
        return "stop"
    if _is_blocked(bb):
        return "blocked"
    if _has_champion(bb):
        return "has_champion"
    if _has_pending_candidate(bb):
        return "has_candidate"
    return "no_candidate"

def validate() -> list[str]:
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
