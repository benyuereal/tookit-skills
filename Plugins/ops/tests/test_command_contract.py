#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T3（R1 测试缺口 3）：12 条 command 渲染统一 + CLI 可解析。

## 防什么（R1 P0-4）

- P5-A 的 12 条 command 用**尖括号**占位（``<card>``/``<tag>``），decision 只替换
  ``{card}``/``{task}``、render 替换 ``<card>`` 且换成卡名 → 同一任务两份命令；
- 6/9 auto 命令与真实 CLI 不符（``op_bootstrap.py -C`` 不存在、claim/promote/
  paired/ablate 缺必填参、deliver 缺 ``--bench-std/--report`` 的 PATH）；
- global.md 要求 agent「命令逐字抄 next 给的」→ 错误命令会直接教坏 agent。

本文件锁四层：
1. **模板语法**：只用 ``{name}``（不许 ``<name>``），变量在 ``command.COMMAND_VARS``；
2. **三路径一致**：decision._render_command == render._render_command
   == executor.plan_execution(...).command（同一 ``pipeline.command``）；
3. **card 变量 = 绝对路径**（不是卡名、不是相对路径）；
4. **auto 命令过 argparse --help**：脚本存在、子命令存在、必填 flag 在 help 里。
"""
from __future__ import annotations

import dataclasses
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

from _fix4_helpers import REPO, make_bb  # noqa: E402

from pipeline import command as CMD  # noqa: E402
from pipeline import decision as D  # noqa: E402
from pipeline import executor as EX  # noqa: E402
from pipeline import render as R  # noqa: E402
from pipeline import task_registry as TR  # noqa: E402

#: 每个 auto task 的 CLI 期望：(脚本仓库相对路径, 子命令或 None, 必填 flag 元组)。
CLI_EXPECT: dict[str, tuple[str, str | None, tuple[str, ...]]] = {
    "card": ("scripts/op_bootstrap.py", None, ("--from-task",)),
    "analyze": (
        "Plugins/ops/skills/op-roofline/derive.py", None, ("-C", "--shape"),
    ),
    "ab_test": ("Plugins/ops/engine/loop.py", "run", ()),
    "ablate": ("Plugins/ops/engine/loop.py", "ablate", ("--champion",)),
    "paired": (
        "Plugins/ops/engine/loop.py", "paired", ("--control", "--candidate"),
    ),
    "claim": ("Plugins/ops/engine/loop.py", "claim", ("--tag",)),
    "promote": ("Plugins/ops/engine/loop.py", "promote", ("--tag",)),
    "deliver": (
        "Plugins/ops/engine/loop.py", "run", ("--bench-std", "--report"),
    ),
}

#: 渲染/CLI 解析时替换运行期占位（只用于「能不能解析」，不代表真实取值）。
SAMPLE = {
    "{card}": "Plugins/ops/skills/op-demo",
    "{tag}": "impl-demo",
    "{shape}": "pub-2048",
    "{control}": "impl-a",
    "{candidate}": "impl-b",
    "{champion}": "impl-a",
    "{changes}": "tile",
    "{model}": "sparse-mla",
}


def _render_sample(template: str) -> str:
    text = template
    for token, value in SAMPLE.items():
        text = text.replace(token, value)
    return text


def _args(command: str) -> list[str]:
    return shlex.split(command)


def test_all_twelve_commands_are_template_clean():
    assert len(TR.TASKS) == 12
    seen: set[str] = set()
    for task in TR.TASKS.values():
        problems = CMD.validate_template(task.command)
        assert not problems, (task.task_type.value, problems)
        for name in CMD.VAR_RE.findall(task.command):
            assert name in CMD.COMMAND_VARS, (task.task_type.value, name)
        # P0-4：所有卡占位必须统一 {card}（不许 <card> 或 <card:...>）
        assert "<card>" not in task.command
        if "{" in task.command:
            seen.update(CMD.VAR_RE.findall(task.command))
    # auto 任务的模板必须带 {card}（其余花括号变量是运行期参数）
    for task_type, (_script, _sub, _flags) in CLI_EXPECT.items():
        template = TR.TASKS[TR.TaskType(task_type)].command
        assert "{card}" in template, (task_type, template)


def test_three_render_paths_agree_and_card_is_absolute():
    """decision / render / executor 渲染**逐字节相同**；card = 绝对路径。"""
    bb = make_bb(
        has_spec=True,
        has_roofline=True,
        has_pending_candidates=True,
        has_impl=True,
        has_records=True,
    )
    card_path = str((REPO / "Plugins/ops/skills/op-moe-layer-l1").resolve())
    # 用真实存在卡路径，验证「绝对路径」而不是卡名
    bb = dataclasses.replace(bb, spec=dataclasses.replace(bb.spec, path=str(card_path)))
    for task in TR.TASKS.values():
        spec = task
        via_command = CMD.render_command(task.command, bb, spec)
        via_decision = D._render_command(D._as_task(None, spec), bb)
        via_render = R._render_command(task.command, bb, spec)
        plan = EX.plan_execution(bb, spec, tasks=TR.TASKS)
        if plan.kind == EX.KIND_MCP:
            # mcp 的 command 只进 notes（不进子进程位），plan.command 恒空
            assert plan.command == ""
            assert via_command == via_decision == via_render
        else:
            assert via_command == via_decision == via_render == plan.command, (
                task.task_type.value, via_command, via_decision, via_render,
                plan.command,
            )
        if "{card}" in task.command:
            assert card_path in via_command, (task.task_type.value, via_command)
            assert "op-moe-layer-l1" not in via_command.replace(card_path, ""), (
                "card 必须渲染成绝对路径，不能只给卡名", via_command)


@pytest.mark.parametrize("task_type", sorted(CLI_EXPECT))
def test_auto_command_parses_with_real_cli(task_type):
    """auto 命令替换运行期占位后，脚本/子命令/必填 flag 都能被真实 argparse 接受。"""
    script_rel, sub, required_flags = CLI_EXPECT[task_type]
    script = REPO / script_rel
    assert script.is_file(), "命令里的脚本不存在：%s" % script

    task = TR.TASKS[TR.TaskType(task_type)]
    rendered = _render_sample(task.command)
    tokens = _args(rendered)
    assert tokens[:2] == ["python3", "-I"], rendered
    assert tokens[2] == script_rel, (tokens, script_rel)
    # --help 能跑通即证明 argparse 接受这条子命令与参数形态
    argv = [sys.executable, "-I", str(script)]
    if sub:
        argv.append(sub)
    argv.append("--help")
    proc = subprocess.run(
        argv, cwd=str(REPO), capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, (
        "命令无法被真实 CLI 解析：%s\nargv=%r\nstderr=%s"
        % (rendered, argv, proc.stderr[-800:])
    )
    help_text = proc.stdout + proc.stderr
    for flag in required_flags:
        assert flag in help_text, (
            "%s 的 help 里没有 %s（命令可能用了不存在的参数）：\n%s"
            % (rendered, flag, help_text[:600])
        )
    # 命令里出现的 flag 必须真的在 help 里（防拼错参数名）
    for token in tokens[3:]:
        if token.startswith("--") and token not in ("--bench-std", "--report", "--from-task"):
            assert token in help_text, (
                "命令参数 %s 不在 CLI help 里：%s" % (token, rendered))


def test_agent_and_mcp_commands_are_marked_as_guidance():
    """agent/mcp 的 command 是「说明」不是单条可执行命令（executor notes 显式标注）。"""
    bb = make_bb(has_spec=True, has_roofline=True)
    for task in TR.TASKS.values():
        plan = EX.plan_execution(bb, task, tasks=TR.TASKS)
        if plan.kind == EX.KIND_AUTO:
            continue
        joined = " ".join(plan.notes)
        if plan.kind == EX.KIND_AGENT:
            assert "requires_agent_execution" in joined, task.task_type.value
            assert "spec_command_is_guidance" in joined, task.task_type.value
        else:
            assert "mcp_call_not_made" in joined, task.task_type.value
            assert "仅说明，不执行" in joined, task.task_type.value
