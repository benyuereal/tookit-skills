#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L1 · Claude Code Hook 协议契约测试（不调模型、不碰 GPU）。

被测对象：`Plugins/ops/hooks/ops_gate.py` —— 本项目**唯一**的 PreToolUse hook。
2026-12-02 合并前这里测的是 `gate_check.py`（第二个 hook，已删）；协议契约不变。

和 L0 的分工：
  L0 问「规矩判得对不对」（直接调 check() 的返回）；
  L1 问「按 Claude Code 的协议接得对不对」——stdin 事件形状、退出码语义、
      stdout 的 {"decision":"block","reason":...}、非 PreToolUse 一律放行、
      以及 hook 自己坏了（垃圾 stdin）绝不误阻断。

协议事实（Claude Code Hooks）：
  * stdin 收一个 JSON 事件，典型形状
    {"hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"..."}}
  * 退出码：0 = 放行；2 = 阻断；**其他退出码 = hook 自身出错，不阻断**。
  * 阻断时 stderr 会回给 agent；部分客户端读 stdout 的 decision JSON。

这里全部走真子进程（stdin → 退出码 → stdout/stderr），不 mock 任何一层，
测的就是 Claude Code 实际触发 hook 的那条调用路径。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK_DIR = Path(__file__).resolve().parent
HOOK = HOOK_DIR / "ops_gate.py"

# 触发规矩 ① 的已知违规命令（直接跑测量脚本，绕过 loop.py）
BENCH_CMD = "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1"
# 普通 Bash 命令（不该被拦）
BENIGN_CMD = "ls -la"


def _pre_tool_use(command, tool_name="Bash", event_name="PreToolUse"):
    """构造标准 PreToolUse 事件。"""
    return {"hook_event_name": event_name, "tool_name": tool_name,
            "tool_input": {"command": command}}


def _run_payload(payload, cwd):
    """把原始 stdin 文本喂给 hook 真进程。"""
    # 同上：本文件测的是**协议**（退出码 + block decision 形状），
    # 调用型门另测。不关会把每条 baseline 放行用例都拦成 exit 2。
    return subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=payload, capture_output=True, text=True,
        cwd=str(cwd), timeout=60,
        env={**os.environ, "OPS_GATE_TOOL_GATE": "off"},
    )


def _run_event(event, cwd):
    """把事件序列化成 JSON 后喂给 hook 真进程。"""
    return _run_payload(json.dumps(event, ensure_ascii=False), cwd)


def _assert_block_protocol(p):
    """断言一次「阻断」同时满足退出码 + stdout 协议。"""
    assert p.returncode == 2, (
        "阻断必须用 exit=2（exit 1/3 会被 Claude Code 当成 hook 出错而放行）；"
        "实际 exit=%r，stderr=%r" % (p.returncode, p.stderr))
    out = p.stdout.strip()
    assert out, "阻断时 stdout 必须给 decision JSON（部分客户端只读 stdout）"
    d = json.loads(out)  # 不是合法 JSON 直接红
    assert d.get("decision") == "block", "decision 必须是 block：%r" % (d,)
    reason = d.get("reason")
    assert isinstance(reason, str) and reason.strip(), (
        "block 必须带非空 reason：%r" % (d,))
    return reason


def _assert_allow_protocol(p):
    """断言一次「放行」：exit 0 且不输出 decision。"""
    assert p.returncode == 0, "放行必须 exit=0，实际 %r" % (p.returncode,)
    assert p.stdout.strip() == "", (
        "放行时不应输出 decision（会误导客户端）：%r" % p.stdout)


# ──────────────────────────── PreToolUse 基本契约 ────────────────────────────

class TestPreToolUseContract:
    def test_block_exit_code_and_stdout_decision(self, tmp_path):
        """PreToolUse + Bash + 直接跑 bench ⇒ exit 2 + stdout decision JSON。
        防：A 方案（纯函数）对了但进程接线错 —— 线上 hook 不生效。"""
        p = _run_event(_pre_tool_use(BENCH_CMD), tmp_path)
        reason = _assert_block_protocol(p)
        assert "禁止直接调用测量脚本" in reason, (
            "reason 必须说明拦的是什么，agent 才能改对：%r" % reason)

    def test_block_stderr_also_carries_reason(self, tmp_path):
        """阻断时 stderr 也要有原因（Claude Code 把 stderr 回给 agent）。
        防：只在 stdout 给原因 → 某些客户端下 agent 看到的是空拒绝。"""
        p = _run_event(_pre_tool_use(BENCH_CMD), tmp_path)
        assert p.stderr.strip(), "阻断时 stderr 不能为空"
        assert "禁止直接调用测量脚本" in p.stderr

    def test_allow_exit_zero_and_no_decision(self, tmp_path):
        """PreToolUse + 普通命令 ⇒ exit 0、stdout 为空。
        防：放行也打印 decision → 客户端误判。"""
        p = _run_event(_pre_tool_use(BENIGN_CMD), tmp_path)
        _assert_allow_protocol(p)
        assert p.stderr.strip() == "", "放行时 stderr 应保持干净"

    def test_allow_with_baseline_loop_command(self, tmp_path):
        """PreToolUse + loop.py run baseline 卡（无 roofline）⇒ 放行。
        防：协议层把合法调用打成阻断，agent 的引擎用法被 hook 反噬。"""
        card = tmp_path / "card"
        card.mkdir()
        (card / "candidates.yaml").write_text(
            "- id: base-1\n  direction: baseline\n  expect: 首轮\n",
            encoding="utf-8")
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run base-1" % card)
        _assert_allow_protocol(_run_event(_pre_tool_use(cmd), tmp_path))


# ──────────────────────────── 事件名路由 ────────────────────────────

class TestEventNameRouting:
    @pytest.mark.parametrize("event_name", [
        "PostToolUse", "UserPromptSubmit", "SessionStart", "Stop",
        "SubagentStop", "Notification", "PreCompact",
    ])
    def test_non_pretooluse_is_always_allowed(self, event_name, tmp_path):
        """非 PreToolUse 事件一律放行（哪怕命令是违规形态）。
        防：hook 不区分事件名 → 在 PostToolUse 上阻断一个已经跑完的命令，
        或者拦掉无关事件，把整个会话搞坏。"""
        p = _run_event(_pre_tool_use(BENCH_CMD, event_name=event_name), tmp_path)
        _assert_allow_protocol(p)

    def test_missing_event_name_defaults_to_pretooluse(self, tmp_path):
        """事件里没有 hook_event_name 时按 PreToolUse 处理（默认值）。
        防：某些客户端/手工调用不带事件名 → 主保护直接失效。"""
        p = _run_event({"tool_name": "Bash",
                        "tool_input": {"command": BENCH_CMD}}, tmp_path)
        assert p.returncode == 2, (
            "缺 hook_event_name 时应按 PreToolUse 处理（fail-closed）")


# ──────────────────────────── tool_input 形状 ────────────────────────────

class TestToolInputShapes:
    def test_tool_input_string_does_not_crash(self, tmp_path):
        """tool_input 是字符串（不是 dict）时不能崩。
        防：hook 假设 tool_input 一定是 dict，遇到非常规客户端/别的工具直接
        AttributeError；虽然不阻断，但日志一片红。"""
        p = _run_event({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                        "tool_input": BENIGN_CMD}, tmp_path)
        _assert_allow_protocol(p)

    def test_tool_input_string_still_enforces_rule(self, tmp_path):
        """tool_input 是字符串且内容是违规命令 ⇒ 仍然要拦（防御性兼容）。
        防：字符串形状被当成「解析不了 → 放行」，成为绕过口。"""
        p = _run_event({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                        "tool_input": BENCH_CMD}, tmp_path)
        _assert_block_protocol(p)

    def test_missing_command_key_is_allowed(self, tmp_path):
        """tool_input 里没有 command ⇒ 放行（Read/Write 等工具本来就没 command）。
        防：对非 Bash 事件报错/误拦。"""
        p = _run_event({"hook_event_name": "PreToolUse", "tool_name": "Write",
                        "tool_input": {"file_path": "/tmp/a"}}, tmp_path)
        _assert_allow_protocol(p)

    def test_tool_input_scalar_never_blocks(self, tmp_path):
        """tool_input 是数字（畸形事件）⇒ 绝不能 exit 2。
        协议规定非 2 退出码 = hook 自身出错、不阻断；这里只要求「别误阻断」。
        防：畸形输入被误判成恶意命令，把 agent 锁死。"""
        p = _run_event({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                        "tool_input": 42}, tmp_path)
        assert p.returncode != 2, (
            "hook 自己解析失败时不能返回 2（那等于阻断）")


# ──────────────────────────── 垃圾 stdin：失败开放 ────────────────────────────

class TestGarbageStdin:
    @pytest.mark.parametrize("payload", ["", "   \n\t ", "null", "[1, 2, 3]"])
    def test_non_event_stdin_never_blocks(self, payload, tmp_path):
        """stdin 是空/null/数组 ⇒ 都不能 exit 2，也不能输出 decision。
        防：hook 把「没有事件」误判成恶意动作，把整个 agent 锁死。"""
        p = _run_payload(payload, tmp_path)
        assert p.returncode != 2, (
            "非事件 stdin 不能误阻断，实际 exit=%r" % (p.returncode,))
        assert "decision" not in p.stdout, "非事件 stdin 不能输出 block decision"

    def test_invalid_json_stdin_blocks_fail_closed(self, tmp_path):
        """stdin 不是 JSON ⇒ exit 2（失败关闭）：门禁自己坏了不能静默放行。
        防：解析异常被当成「放行」—— ops_gate 的设计是失败关闭
        （tests/test_ops_gate.py::TestFailClosed 守这条）。"""
        p = _run_payload("这不是 JSON {", tmp_path)
        assert p.returncode == 2, "无效 stdin 必须失败关闭（exit 2）"
        assert "自己坏了" in p.stderr
        d = json.loads(p.stdout.strip())
        assert d.get("decision") == "block"


# ──────────────────────────── matcher=Bash 下的命令形态矩阵 ────────────────────────────

class TestCommandShapes:
    @pytest.mark.parametrize("command", [
        "cd /workspace && python3 bench/ab.py",          # &&
        "true; python3 bench/ab.py",                      # ;
        'python3 "bench/ab.py"',                          # 引号
        "python3 '/abs/path/bench/ab.py' --x",            # 引号 + 绝对路径
        "python3 /workspace/skill/Plugins/ops/skills/"
        "op-flash-mla/bench/acc_probe.py",                # 绝对路径
        "bash -lc 'python3 bench/ab.py'",                 # shell 包装
        "python3 acc_probe.py --iters 10",                # 裸文件名
    ])
    def test_blocking_command_shapes(self, command, tmp_path):
        """matcher=Bash 下各种命令写法都要命中规矩 ①。
        防：只测 `python3 bench/ab.py` 一种写法，换个引用方式就漏。"""
        p = _run_event(_pre_tool_use(command), tmp_path)
        _assert_block_protocol(p)

    @pytest.mark.parametrize("command", [
        "ls -la",
        "git status --short",
        "cat report.md",
        "python3 --version",
        "cd /tmp && ls",
        "grep -r roofline .",
        "echo 'done'",
    ])
    def test_allowed_command_shapes(self, command, tmp_path):
        """普通 Bash 命令一律放行。
        防：拦测量拦成「所有 Bash 都拦」，agent 无法工作。"""
        _assert_allow_protocol(_run_event(_pre_tool_use(command), tmp_path))

    def test_command_with_extra_event_fields(self, tmp_path):
        """真实事件还带 session_id / transcript_path / cwd 等字段，不能影响判定。
        防：hook 只认「最小事件」测试，线上多字段就解析错误。"""
        event = {
            "session_id": "abc-123",
            "transcript_path": "/tmp/transcript.jsonl",
            "cwd": "/workspace",
            "permission_mode": "bypassPermissions",
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": BENCH_CMD, "description": "run bench",
                           "timeout": 120000},
        }
        _assert_block_protocol(_run_event(event, tmp_path))


# ──────────────────────────── 退出码集合 ────────────────────────────

class TestExitCodeSet:
    def test_exit_codes_are_only_0_or_2_for_wellformed_events(self, tmp_path):
        """合法事件只允许 0 / 2 两种退出码。
        防：hook 抛异常/返回别的码 → Claude Code 把「hook 坏了」和「允许」混同，
        门禁静默失效。"""
        events = [
            _pre_tool_use(BENCH_CMD),
            _pre_tool_use(BENIGN_CMD),
            {"hook_event_name": "Stop", "tool_name": "Bash",
             "tool_input": {"command": BENCH_CMD}},
            {"hook_event_name": "PreToolUse", "tool_input": {}},
        ]
        for event in events:
            p = _run_event(event, tmp_path)
            assert p.returncode in (0, 2), (
                "合法事件只应有 exit 0/2，实际 %r（事件=%r）"
                % (p.returncode, event))
