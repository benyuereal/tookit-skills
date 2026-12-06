#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5-A 验收：``tasks/<task>/task.py``（机器契约）+ ``prompts/tasks/<task>.md``（prompt）
+ ``pipeline/task_registry.py``（loader）。

锁十二件事（缺一件，P5-A 的结构就退化成「第三张手抄表」）：

1. **12 目录 / 12 prompt 全覆盖**：``tasks/<task>/task.py`` 与
   ``prompts/tasks/<task>.md`` 一一对应，没有孤儿/缺件/多余文件。
2. **task.py 只做声明**：AST 检查无 ``def run/execute``（实际无任何函数）、无 I/O/
   subprocess/网络 import、无 ``if __name__`` 执行块；顶层只有 import/常量/SPEC。
3. **SPEC 是机器契约**：直接 import 每个 task.py → ``SPEC`` 是 TaskSpec、machine 字段
   与 loader 注入前一致、``instrument``/``prompt_addendum`` 不由 task.py 提供。
4. **prompt front-matter 完整**：6 字段（objective/steps/acceptance/prohibited/
   output_contract）齐全非空；正文非空；loader 解析出的 Instrument 与文件一致。
5. **prompt 硬规则**：全文件不得含 ``2>/dev/null`` / ``OPS_GATE_PERF_EVIDENCE=off``
   / 绕门提示。
6. **loader 注入 + 严格校验**：TASKS 12 条 ``validate()==[]``、
   ``instrument is not None``、``prompt_addendum = prompts/tasks/<task>.md``。
7. **loader 严格失败**：缺目录/缺 task.py/import 出错/SPEC 类型错/prompt 缺字段/
   正文空/禁止词/多余文件/未知目录/孤儿 prompt → 抛 TaskRegistryError，不静默。
8. **loader 幂等**：``load_all() is load_all()``；clear_cache 后重新加载得到相等结果。
9. **工具三向一致**：``ToolBinding.tool`` 在 ``tools/registry.py`` 存在且
   ``collects`` 与 ToolSpec.collects 一致（``none`` → None）。
10. **gate/hook 可解析**：gate id 在 ``pipeline/gates.py::GATES``；hook 函数在
    ``hooks/ops_gate.py`` 存在且逐字等于 ``HOOK_GATE_HINTS[gate]``（stage 机删除后
    门判定层的单一来源，见 docs/design/DELSTAGE.md）。
11. **12 类一致**：TaskType 12 值 = ``nextstep.TASK_TYPES``（AST，不 import engine）
    = ``ACTION_KIND_BY_TASK`` 的 12 个 task 键。
12. **prompt_key 5 组合 + 优先级**（真实 Blackboard）：stop > blocked >
    has_champion > has_candidate > no_candidate（不建 CardState）。

另锁：Phase 仅展示（7 值、SELECT_PLAN 保留未用）、executor 取值、JSON 往返、
本轨「不接线」（运行时文件不引用 task_registry）。
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
HOOKS = OPS / "hooks"
TASKS_ROOT = OPS / "tasks"
PROMPTS_ROOT = OPS / "prompts" / "tasks"
STATES_DIR = OPS / "prompts" / "stages"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

from pipeline import blackboard as BB  # noqa: E402
from pipeline import contracts as C  # noqa: E402
from pipeline import gates as G  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

def _tools_registry():
    """按路径加载 ``tools/registry.py``（stage 机删除后工具清单的唯一真源）。"""
    key = "_delstage_tools_registry"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(OPS / "tools" / "registry.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[key]
        raise
    return module


TOOLS = _tools_registry()

TASK_VALUES = tuple(member.value for member in TR.TaskType)
TASK_DIRS = {path.name for path in TASKS_ROOT.iterdir() if path.is_dir()}
PROMPT_FILES = {path.stem for path in PROMPTS_ROOT.glob("*.md")}
FRONT_MATTER_FIELDS = {
    "objective",
    "steps",
    "acceptance",
    "prohibited",
    "output_contract",
}
#: 业主裁决 Q2 的过渡 gate 映射（P5-C 会改名 task gate）。
EXPECTED_GATE = {
    "card": "s0_intake_gate",
    "analyze": "s1_profile_gate",
    "direction": "s2_route_gate",
    "implement": "s4_implement_gate",
    "isa": "s4_implement_gate",
    "ab_test": "s5_verify_gate",
    "ablate": "s5_verify_gate",
    "paired": "s5_verify_gate",
    "claim": "s6_sediment_gate",
    "promote": "s6_sediment_gate",
    "deliver": "s6_sediment_gate",
    "sediment": "s6_sediment_gate",
}
#: P5-A 给每个 task 的 executor 默认值（P5-B executor 消费）。
EXPECTED_EXECUTOR = {
    "card": "auto",
    "analyze": "auto",
    "direction": "agent",
    "implement": "agent",
    "ab_test": "auto",
    "ablate": "auto",
    "isa": "mcp",
    "paired": "auto",
    "claim": "auto",
    "promote": "auto",
    "deliver": "auto",
    "sediment": "mcp",
}
FORBIDDEN_PROMPT_TOKENS = (
    "2>/dev/null",
    "OPS_GATE_PERF_EVIDENCE=off",
    "绕过门",
    "绕过 gate",
    "跳过 gate",
    "忽略门禁",
)
FORBIDDEN_IMPORT_MODULES = {
    "os",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "ctypes",
    "multiprocessing",
}
FORBIDDEN_CALL_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "system",
    "popen",
    "Popen",
    "run",
    "execute",
    "check_output",
    "check_call",
    "remove",
    "unlink",
    "rename",
    "rmdir",
    "mkdir",
    "makedirs",
    "write_text",
    "write_bytes",
    "read_text",
    "urlopen",
}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _import_task_module(task_value: str):
    """直接 import 一个 task.py（不经 loader），返回模块。"""
    path = TASKS_ROOT / task_value / "task.py"
    key = "_p5a_test_direct_" + task_value
    spec = importlib.util.spec_from_file_location(key, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(key, None)
    return module


def _blackboard(**changes) -> BB.Blackboard:
    base = BB.Blackboard(
        spec=BB.CardSpec(card="op-demo", shapes=("M",)),
        stage=C.StageId.S0_INTAKE,
    )
    return dataclasses.replace(base, **changes)


def _split_front_matter(text: str) -> tuple[str, str]:
    lines = text.replace("\r\n", "\n").split("\n")
    assert lines[0].strip() == "---", "首行必须是 front-matter 起始 ---"
    closing = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    return "\n".join(lines[1:closing]), "\n".join(lines[closing + 1:]).strip()


def _clone_tree(tmp_path: Path) -> tuple[Path, Path]:
    """复制真实 tasks/ 与 prompts/tasks/ 到临时目录（严格失败用例用）。"""
    tasks = tmp_path / "tasks"
    prompts = tmp_path / "prompts"
    shutil.copytree(TASKS_ROOT, tasks, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PROMPTS_ROOT, prompts, ignore=shutil.ignore_patterns("__pycache__"))
    return tasks, prompts


def _load_clone(tasks: Path, prompts: Path):
    TR.clear_cache()
    return TR.load_all(tasks_root=tasks, prompts_root=prompts)


# ---------------------------------------------------------------------------
# 1. 12 目录 / 12 prompt 全覆盖
# ---------------------------------------------------------------------------
def test_twelve_task_dirs_covered():
    assert TASK_DIRS == set(TASK_VALUES)
    assert len(TASK_DIRS) == 12
    for value in TASK_VALUES:
        directory = TASKS_ROOT / value
        assert directory.is_dir(), "缺 task 目录：%s" % value
        assert (directory / "task.py").is_file(), "缺 %s/task.py" % value


def test_task_dirs_contain_only_task_py():
    """机器契约目录只放 task.py；prompt 正文按职责在 prompts/tasks/。"""
    for value in TASK_VALUES:
        files = {
            path.name for path in (TASKS_ROOT / value).iterdir()
            if path.is_file() and not path.name.startswith(".")
        }
        assert files == {"task.py"}, "%s 目录多了内容：%s" % (value, sorted(files))
        assert not (TASKS_ROOT / value / "prompt.md").exists()


def test_twelve_prompt_files_covered():
    assert PROMPT_FILES == set(TASK_VALUES)
    assert len(PROMPT_FILES) == 12
    for value in TASK_VALUES:
        path = PROMPTS_ROOT / (value + ".md")
        assert path.is_file(), "缺 prompt 文件：%s" % path
        assert path.read_text(encoding="utf-8").strip(), "%s 为空" % path


def test_no_yaml_or_schema_files():
    """rev6：不用 YAML 契约/schema 文件（Python 即 schema）。"""
    assert not (TASKS_ROOT / "_schema").exists()
    assert not list(TASKS_ROOT.rglob("*.yaml"))
    assert not list(TASKS_ROOT.rglob("*.yml"))
    assert not list(TASKS_ROOT.rglob("*.json"))


def test_readme_index_covers_twelve_tasks():
    readme = TASKS_ROOT / "README.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    for value in TASK_VALUES:
        assert "`%s`" % value in text, "README 索引缺 %s" % value
    assert "executor" in text and "phase" in text


# ---------------------------------------------------------------------------
# 2. task.py 只做声明（AST 检查：无 run/execute、无 I/O、无副作用）
# ---------------------------------------------------------------------------
TOP_LEVEL_ALLOWED = (ast.Expr, ast.Import, ast.ImportFrom, ast.Assign, ast.If)
MODULE_ASSIGN_TARGETS = {"_OPS", "SPEC"}


@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_task_py_is_declaration_only(task_value):
    tree = _ast(TASKS_ROOT / task_value / "task.py")
    # a) 没有任何函数/类定义（自然没有 def run()/execute()）
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)), (
            "%s/task.py 不允许定义函数（只做声明）" % task_value
        )
        assert not isinstance(node, ast.ClassDef), "%s/task.py 不允许定义类" % task_value
    # b) 顶层只允许 import / 常量 / SPEC / sys.path 引导 If
    for node in tree.body:
        assert isinstance(node, TOP_LEVEL_ALLOWED), (
            "%s/task.py 顶层出现不允许的语句：%s" % (task_value, type(node).__name__)
        )
        if isinstance(node, ast.If):
            assert isinstance(node.test, ast.Compare), "只允许 sys.path 引导 if"
            assert "__name__" not in ast.dump(node.test), "不允许 if __name__ == '__main__'"
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert isinstance(target, ast.Name)
                assert target.id in MODULE_ASSIGN_TARGETS, (
                    "%s/task.py 顶层只允许常量 %s，出现 %r"
                    % (task_value, sorted(MODULE_ASSIGN_TARGETS), target.id)
                )
    # c) 恰好一个 SPEC = TaskSpec(...)
    spec_assigns = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SPEC" for t in node.targets)
    ]
    assert len(spec_assigns) == 1
    call = spec_assigns[0].value
    assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    assert call.func.id == "TaskSpec"


@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_task_py_has_no_io_imports_or_calls(task_value):
    tree = _ast(TASKS_ROOT / task_value / "task.py")
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else ""
            )
            assert name not in FORBIDDEN_CALL_NAMES, (
                "%s/task.py 出现副作用调用：%s()" % (task_value, name)
            )
    assert not (imported_roots & FORBIDDEN_IMPORT_MODULES), (
        "%s/task.py 出现副作用 import：%s"
        % (task_value, sorted(imported_roots & FORBIDDEN_IMPORT_MODULES))
    )
    allowed_roots = {"__future__", "sys", "pathlib", "pipeline"}
    assert imported_roots <= allowed_roots, (
        "%s/task.py 只允许 import %s，实际 %s"
        % (task_value, sorted(allowed_roots), sorted(imported_roots))
    )


# ---------------------------------------------------------------------------
# 3. SPEC 是机器契约（task.py 不含 instrument / prompt）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_task_py_spec_machine_contract(task_value):
    module = _import_task_module(task_value)
    raw = module.SPEC
    loader_spec = TR.TASKS[TR.TaskType(task_value)]
    assert isinstance(raw, TR.TaskSpec)
    assert raw.task_type is TR.TaskType(task_value)
    assert raw.instrument is None, "task.py 不许写 instrument（在 prompts/tasks/）"
    assert raw.prompt_addendum is None, "task.py 不许写 prompt 路径（loader 派生）"
    for field in (
        "task_type",
        "phase",
        "purpose",
        "upstream",
        "downstream",
        "tools",
        "gate",
        "hook_gates",
        "command",
        "executor",
        "fallback",
        "retryable",
        "external_inputs",
    ):
        assert getattr(raw, field) == getattr(loader_spec, field), (
            "%s.%s 与 loader 注入结果不一致" % (task_value, field)
        )


def test_card_upstream_empty_external_inputs_not_evidence():
    """FIX1（P5-F 报告 S3）：card 不消费已入库 artifact，外部材料走 external_inputs。"""
    spec = TR.TASKS[TR.TaskType.CARD]
    assert spec.upstream == (), "SPEC 是 card 的产物，不能同时当 upstream（语义矛盾）"
    assert spec.external_inputs == ("task.md", "reference")
    assert spec.validate() == []
    # 外部输入只描述材料，不声称任何 ArtifactKind；不参与 evidence 校验
    assert all(isinstance(item, str) for item in spec.external_inputs)

    payload = json.loads(json.dumps(spec.to_dict(), ensure_ascii=False))
    assert payload["upstream"] == []
    assert payload["external_inputs"] == ["task.md", "reference"]
    assert TR.TaskSpec.from_dict(payload) == spec


def test_upstream_empty_without_external_inputs_rejected():
    """upstream 为空必须声明 external_inputs 兜底（缺入口条件不许做）。"""
    payload = TR.TASKS[TR.TaskType.CARD].to_dict()
    payload["external_inputs"] = []
    spec = TR.TaskSpec.from_dict(payload)
    assert any("upstream 不能为空" in item for item in spec.validate()), spec.validate()

    bad = TR.TaskSpec.from_dict(dict(spec.to_dict(), external_inputs=["task.md", "task.md"]))
    assert any("external_inputs 有重复项" in item for item in bad.validate())


# ---------------------------------------------------------------------------
# 4. prompt front-matter 完整（6 字段 + 正文）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_prompt_front_matter_complete(task_value):
    path = PROMPTS_ROOT / (task_value + ".md")
    text = path.read_text(encoding="utf-8")
    front, body = _split_front_matter(text)
    payload = yaml.safe_load(front)
    assert isinstance(payload, dict)
    assert set(payload) == FRONT_MATTER_FIELDS, (
        "%s front-matter 字段不符：%s" % (task_value, sorted(payload))
    )
    for field in ("objective", "output_contract"):
        assert isinstance(payload[field], str) and payload[field].strip()
        assert "\n" not in payload[field]
    for field in ("steps", "acceptance", "prohibited"):
        assert isinstance(payload[field], list) and payload[field]
        assert all(isinstance(item, str) and item.strip() for item in payload[field])
    assert 3 <= len(payload["steps"]) <= 6
    assert body, "%s prompt 正文不能为空（P5-A 至少占位）" % task_value


@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_loader_instrument_matches_prompt_file(task_value):
    path = PROMPTS_ROOT / (task_value + ".md")
    front, _ = _split_front_matter(path.read_text(encoding="utf-8"))
    expected = yaml.safe_load(front)
    spec = TR.TASKS[TR.TaskType(task_value)]
    assert isinstance(spec.instrument, TR.Instrument)
    assert spec.instrument.to_dict() == {
        "objective": expected["objective"],
        "steps": expected["steps"],
        "acceptance": expected["acceptance"],
        "prohibited": expected["prohibited"],
        "output_contract": expected["output_contract"],
    }
    assert spec.instrument.validate() == []


@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_prompt_has_no_forbidden_tokens(task_value):
    text = (PROMPTS_ROOT / (task_value + ".md")).read_text(encoding="utf-8")
    for token in FORBIDDEN_PROMPT_TOKENS:
        assert token not in text, "%s prompt 含禁止词 %r" % (task_value, token)


def test_instruments_are_distinct_and_have_guardrails():
    objectives = [spec.instrument.objective for spec in TR.TASKS.values()]
    assert len(set(objectives)) == 12
    all_prohibited = "".join(
        "".join(spec.instrument.prohibited) for spec in TR.TASKS.values()
    )
    for word in ("证据", "伪造", "口径", "隐藏"):
        assert word in all_prohibited, "prohibited 全表缺硬禁止主题：%s" % word
    for spec in TR.TASKS.values():
        assert spec.instrument.prohibited


# ---------------------------------------------------------------------------
# 5. loader 注入 + 严格校验
# ---------------------------------------------------------------------------
def test_twelve_tasks_loaded_and_valid():
    assert len(TR.TASKS) == 12
    assert set(TR.TASKS) == set(TR.TaskType)
    assert tuple(TR.TASKS) == tuple(TR.TaskType)
    assert TR.validate() == []
    for task_type, spec in TR.TASKS.items():
        assert isinstance(spec, TR.TaskSpec)
        assert spec.validate() == [], (task_type.value, spec.validate())
        assert spec.prompt_addendum == "Plugins/ops/prompts/tasks/%s.md" % task_type.value
        assert TR.prompt_addendum_path(task_type) == spec.prompt_addendum
        assert isinstance(spec.instrument, TR.Instrument)


def test_registry_validate_detects_missing_instrument():
    spec = TR.TASKS[TR.TaskType.CARD]
    raw = dataclasses.replace(
        spec, instrument=None, prompt_addendum=None
    )
    problems = raw.validate()
    assert any("instrument" in item for item in problems)
    assert any("prompt_addendum" in item for item in problems)


def test_gate_mapping_and_resolvable():
    assert {task.value: spec.gate for task, spec in TR.TASKS.items()} == EXPECTED_GATE
    for spec in TR.TASKS.values():
        assert spec.gate in G.GATES, "gate 未注册：%r" % spec.gate
        assert callable(G.GATES[spec.gate])


def test_hook_gates_exist_and_copy_gate_hints():
    tree = _ast(HOOKS / "ops_gate.py")
    names = {
        node.name for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for spec in TR.TASKS.values():
        assert spec.hook_gates
        missing = [name for name in spec.hook_gates if name not in names]
        assert not missing, "%s 的 hook 门不存在：%s" % (spec.task_type.value, missing)
        assert spec.hook_gates == G.HOOK_GATE_HINTS[spec.gate], (
            "%s 的 hook_gates 与 HOOK_GATE_HINTS 漂移" % spec.task_type.value
        )


@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_tools_come_from_registry(task_value):
    registry = TOOLS
    assert Path(registry.__file__).resolve() == (OPS / "tools" / "registry.py").resolve()
    specs_by_id = {spec.id: spec for spec in registry.SPECS}
    task = TR.TASKS[TR.TaskType(task_value)]
    assert task.tools
    for binding in task.tools:
        assert isinstance(binding, TR.ToolBinding)
        tool_spec = specs_by_id[binding.tool]
        if tool_spec.collects == "none":
            assert binding.collects is None
        else:
            assert binding.collects is C.ArtifactKind(tool_spec.collects)
        assert isinstance(binding.required, bool)


def test_executor_defaults():
    assert {task.value: spec.executor.value for task, spec in TR.TASKS.items()} == (
        EXPECTED_EXECUTOR
    )
    assert set(EXPECTED_EXECUTOR.values()) <= {member.value for member in TR.Executor}


# ---------------------------------------------------------------------------
# 6. loader 严格失败（不静默、不部分加载）
# ---------------------------------------------------------------------------
def test_loader_rejects_missing_task_dirs(tmp_path):
    empty = tmp_path / "tasks"
    empty.mkdir()
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(empty, PROMPTS_ROOT)
    assert "缺 task 目录" in str(excinfo.value)


def test_loader_rejects_missing_task_py(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    (tasks / "card" / "task.py").unlink()
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "card" in str(excinfo.value) and "task.py" in str(excinfo.value)


def test_loader_rejects_import_side_effect(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    path = tasks / "analyze" / "task.py"
    path.write_text(
        path.read_text(encoding="utf-8") + "\nraise RuntimeError('boom')\n",
        encoding="utf-8",
    )
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "导入失败" in str(excinfo.value)


def test_loader_rejects_wrong_spec_type(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    path = tasks / "card" / "task.py"
    path.write_text(
        path.read_text(encoding="utf-8") + "\nSPEC = object()\n", encoding="utf-8"
    )
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "必须是 TaskSpec" in str(excinfo.value)


def test_loader_rejects_missing_front_matter_field(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    path = prompts / "card.md"
    text = path.read_text(encoding="utf-8")
    front, body = _split_front_matter(text)
    front = "\n".join(
        line for line in front.split("\n") if not line.startswith("objective:")
    )
    path.write_text("---\n%s\n---\n\n%s\n" % (front, body), encoding="utf-8")
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "objective" in str(excinfo.value)


def test_loader_rejects_empty_prompt_body(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    path = prompts / "card.md"
    front, _ = _split_front_matter(path.read_text(encoding="utf-8"))
    path.write_text("---\n%s\n---\n\n" % front, encoding="utf-8")
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "正文不能为空" in str(excinfo.value)


def test_loader_rejects_forbidden_prompt_token(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    path = prompts / "card.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n不要报错：2>/dev/null\n", encoding="utf-8"
    )
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "禁止词" in str(excinfo.value)


def test_loader_rejects_extra_file_in_task_dir(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    (tasks / "card" / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "多余文件" in str(excinfo.value)


def test_loader_rejects_unknown_task_dir(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    unknown = tasks / "unknown_task"
    unknown.mkdir()
    (unknown / "task.py").write_text("SPEC = None\n", encoding="utf-8")
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "未知 task 目录" in str(excinfo.value)


def test_loader_rejects_orphan_prompt(tmp_path):
    tasks, prompts = _clone_tree(tmp_path)
    shutil.copyfile(prompts / "card.md", prompts / "orphan.md")
    with pytest.raises(TR.TaskRegistryError) as excinfo:
        _load_clone(tasks, prompts)
    assert "孤儿 prompt" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 7. loader 幂等 / 缓存
# ---------------------------------------------------------------------------
def test_loader_is_idempotent():
    first = TR.load_all()
    second = TR.load_all()
    assert first is second
    assert TR.TASKS is first
    assert TR.load_task(TR.TaskType.CARD) is first[TR.TaskType.CARD]
    TR.clear_cache()
    try:
        reloaded = TR.load_all()
        assert reloaded == first
        assert reloaded is not first
        assert reloaded[TR.TaskType.CARD] == first[TR.TaskType.CARD]
    finally:
        TR.clear_cache()
        TR.load_all()


# ---------------------------------------------------------------------------
# 8. 12 类一致（nextstep / ACTION_KIND）
# ---------------------------------------------------------------------------
def _assigned_literal(path: Path, name: str):
    tree = _ast(path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError("源码找不到 %s 字面量：%s" % (name, path))


def test_task_types_match_nextstep_source():
    expected = _assigned_literal(ENGINE / "nextstep.py", "TASK_TYPES")
    assert tuple(expected) == TASK_VALUES
    assert len(expected) == 12


def test_task_types_match_action_kind_mapping():
    keys = tuple(C.ACTION_KIND_BY_TASK)
    assert keys[:12] == TASK_VALUES
    for value in TASK_VALUES:
        assert isinstance(C.ACTION_KIND_BY_TASK[value], C.ActionKind)


# ---------------------------------------------------------------------------
# 9. Phase（仅展示）+ prompt_key（5 组合优先级）
# ---------------------------------------------------------------------------
def test_phase_enum_has_seven_values_in_order():
    assert tuple(member.value for member in TR.Phase) == (
        "intake",
        "profile",
        "route",
        "select_plan",
        "implement",
        "verify",
        "sediment",
    )


def test_phase_for_and_task_for_phase_roundtrip():
    for task_type in TR.TaskType:
        phase = TR.phase_for(task_type)
        assert isinstance(phase, TR.Phase)
        assert task_type in TR.task_for_phase(phase)
    assert tuple(TR.task_for_phase(TR.Phase.INTAKE)) == (TR.TaskType.CARD,)
    assert tuple(TR.task_for_phase(TR.Phase.PROFILE)) == (TR.TaskType.ANALYZE,)
    assert tuple(TR.task_for_phase(TR.Phase.ROUTE)) == (TR.TaskType.DIRECTION,)
    assert tuple(TR.task_for_phase(TR.Phase.IMPLEMENT)) == (
        TR.TaskType.IMPLEMENT,
        TR.TaskType.ISA,
    )
    assert tuple(TR.task_for_phase(TR.Phase.VERIFY)) == (
        TR.TaskType.AB_TEST,
        TR.TaskType.ABLATE,
        TR.TaskType.PAIRED,
    )
    assert tuple(TR.task_for_phase(TR.Phase.SEDIMENT)) == (
        TR.TaskType.CLAIM,
        TR.TaskType.PROMOTE,
        TR.TaskType.DELIVER,
        TR.TaskType.SEDIMENT,
    )


def test_select_plan_phase_is_reserved_but_unused():
    assert tuple(TR.task_for_phase(TR.Phase.SELECT_PLAN)) == ()
    assert TR.Phase.SELECT_PLAN not in {spec.phase for spec in TR.TASKS.values()}


def test_prompt_keys_match_existing_state_templates():
    stems = {path.stem for path in STATES_DIR.glob("*.md")}
    assert stems == set(TR.PROMPT_KEYS)
    assert tuple(TR.PROMPT_KEYS) == (
        "stop",
        "blocked",
        "has_champion",
        "has_candidate",
        "no_candidate",
    )


def test_prompt_key_five_states():
    assert TR.prompt_key(_blackboard()) == "no_candidate"
    assert TR.prompt_key(
        _blackboard(candidates=[BB.CandidateState(id="c1", status="todo")])
    ) == "has_candidate"
    assert TR.prompt_key(
        _blackboard(best=BB.BestKnown(tag="v1", shape="M", ms=0.1))
    ) == "has_champion"
    assert TR.prompt_key(
        _blackboard(stop=BB.StopState(action="blocked"))
    ) == "blocked"
    assert TR.prompt_key(
        _blackboard(stop=BB.StopState(should_stop=True, reason="achieved"))
    ) == "stop"


def test_prompt_key_priority():
    bb = _blackboard(
        stop=BB.StopState(should_stop=True, action="blocked"),
        best=BB.BestKnown(tag="v1", shape="M", ms=0.1),
        candidates=[BB.CandidateState(id="c1", status="todo")],
    )
    assert TR.prompt_key(bb) == "stop"
    bb = _blackboard(
        stop=BB.StopState(action="blocked"),
        best=BB.BestKnown(tag="v1", shape="M", ms=0.1),
        candidates=[BB.CandidateState(id="c1", status="todo")],
    )
    assert TR.prompt_key(bb) == "blocked"
    bb = _blackboard(
        best=BB.BestKnown(tag="v1", shape="M", ms=0.1),
        candidates=[BB.CandidateState(id="c1", status="todo")],
    )
    assert TR.prompt_key(bb) == "has_champion"


def test_prompt_key_ignores_dead_candidates_and_accepts_action_blocked():
    bb = _blackboard(candidates=[BB.CandidateState(id="c1", status="dead")])
    assert TR.prompt_key(bb) == "no_candidate"
    action = C.Action(kind=C.ActionKind.BLOCKED, reason="缺 roofline 证据")
    assert TR.prompt_key(_blackboard(next_action=action)) == "blocked"
    for scenario in (
        _blackboard(),
        _blackboard(best=BB.BestKnown(tag="v1", shape="M", ms=0.1)),
        _blackboard(stop=BB.StopState(should_stop=True)),
    ):
        assert TR.prompt_key(scenario) in TR.PROMPT_KEYS


# ---------------------------------------------------------------------------
# 10. JSON 往返
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_task_spec_json_roundtrip(task_value):
    spec = TR.TASKS[TR.TaskType(task_value)]
    payload = json.loads(json.dumps(spec.to_dict(), ensure_ascii=False))
    restored = TR.TaskSpec.from_dict(payload)
    assert restored == spec
    assert restored.to_dict() == spec.to_dict()


def test_task_py_raw_spec_json_roundtrip():
    raw = _import_task_module("card").SPEC
    payload = json.loads(json.dumps(raw.to_dict(), ensure_ascii=False))
    restored = TR.TaskSpec.from_dict(payload)
    assert restored == raw
    assert restored.instrument is None
    assert restored.prompt_addendum is None


def test_from_dict_rejects_unknown_or_missing_fields():
    payload = TR.TASKS[TR.TaskType.CARD].to_dict()
    with pytest.raises(C.ContractError):
        TR.TaskSpec.from_dict({**payload, "typo_field": 1})
    without_purpose = dict(payload)
    without_purpose.pop("purpose")
    with pytest.raises(C.ContractError):
        TR.TaskSpec.from_dict(without_purpose)


# ---------------------------------------------------------------------------
# 11. 纯声明层边界（不 import engine / 不接线）
# ---------------------------------------------------------------------------
def test_task_registry_does_not_import_engine():
    tree = _ast(OPS / "pipeline" / "task_registry.py")
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert "contracts" in imported, imported
    assert not any("engine" in name for name in imported), imported


def test_task_registry_not_wired_into_runtime_yet():
    runtime_files = [
        ENGINE / "loop.py",
        ENGINE / "nextstep.py",
        ENGINE / "persist.py",
        # DELSTAGE：stage 机 scheduler.py 已删除；门判定层 gates.py 是该层现存的
        # 运行时代用品，也不许被 task_registry 反向接线。
        OPS / "pipeline" / "gates.py",
        HOOKS / "ops_gate.py",
    ]
    for path in runtime_files:
        assert "task_registry" not in path.read_text(encoding="utf-8"), (
            "%s 已接线（P5-A 不应改运行时）" % path
        )
