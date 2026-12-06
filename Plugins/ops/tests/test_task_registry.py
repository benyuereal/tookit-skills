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
from pipeline import stage_registry as SR  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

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

def _ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))

def _clone_tree(tmp_path: Path) -> tuple[Path, Path]:
    tasks = tmp_path / "tasks"
    prompts = tmp_path / "prompts"
    shutil.copytree(TASKS_ROOT, tasks, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(PROMPTS_ROOT, prompts, ignore=shutil.ignore_patterns("__pycache__"))
    return tasks, prompts

def _load_clone(tasks: Path, prompts: Path):
    TR.clear_cache()
    return TR.load_all(tasks_root=tasks, prompts_root=prompts)

def test_twelve_task_dirs_covered():
    assert TASK_DIRS == set(TASK_VALUES)
    assert len(TASK_DIRS) == 12
    for value in TASK_VALUES:
        directory = TASKS_ROOT / value
        assert directory.is_dir(), "缺 task 目录：%s" % value
        assert (directory / "task.py").is_file(), "缺 %s/task.py" % value
TOP_LEVEL_ALLOWED = (ast.Expr, ast.Import, ast.ImportFrom, ast.Assign, ast.If)
MODULE_ASSIGN_TARGETS = {"_OPS", "SPEC"}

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

def test_gate_mapping_and_resolvable():
    assert {task.value: spec.gate for task, spec in TR.TASKS.items()} == EXPECTED_GATE
    for spec in TR.TASKS.values():
        assert spec.gate in SR.GATES, "gate 未注册：%r" % spec.gate
        assert callable(SR.GATES[spec.gate])

@pytest.mark.parametrize("task_value", TASK_VALUES)
def test_tools_come_from_registry(task_value):
    registry = SR.TOOLS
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
