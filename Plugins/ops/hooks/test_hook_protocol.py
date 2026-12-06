import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK_DIR = Path(__file__).resolve().parent
HOOK = HOOK_DIR / "ops_gate.py"

BENCH_CMD = "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1"
BENIGN_CMD = "ls -la"

def _pre_tool_use(command, tool_name="Bash", event_name="PreToolUse"):
    return {"hook_event_name": event_name, "tool_name": tool_name,
            "tool_input": {"command": command}}

def _run_payload(payload, cwd):
    return subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=payload, capture_output=True, text=True,
        cwd=str(cwd), timeout=60,
        env={**os.environ, "OPS_GATE_TOOL_GATE": "off"},
    )

def _run_event(event, cwd):
    return _run_payload(json.dumps(event, ensure_ascii=False), cwd)

def _assert_block_protocol(p):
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
    assert p.returncode == 0, "放行必须 exit=0，实际 %r" % (p.returncode,)
    assert p.stdout.strip() == "", (
        "放行时不应输出 decision（会误导客户端）：%r" % p.stdout)

class TestPreToolUseContract:
    def test_block_exit_code_and_stdout_decision(self, tmp_path):
        p = _run_event(_pre_tool_use(BENCH_CMD), tmp_path)
        reason = _assert_block_protocol(p)
        assert "禁止直接调用测量脚本" in reason, (
            "reason 必须说明拦的是什么，agent 才能改对：%r" % reason)
    def test_block_stderr_also_carries_reason(self, tmp_path):
        p = _run_event(_pre_tool_use(BENCH_CMD), tmp_path)
        assert p.stderr.strip(), "阻断时 stderr 不能为空"
        assert "禁止直接调用测量脚本" in p.stderr
    def test_allow_exit_zero_and_no_decision(self, tmp_path):
        p = _run_event(_pre_tool_use(BENIGN_CMD), tmp_path)
        _assert_allow_protocol(p)
        assert p.stderr.strip() == "", "放行时 stderr 应保持干净"
    def test_allow_with_baseline_loop_command(self, tmp_path):
        card = tmp_path / "card"
        card.mkdir()
        (card / "candidates.yaml").write_text(
            "- id: base-1\n  direction: baseline\n  expect: 首轮\n",
            encoding="utf-8")
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run base-1" % card)
        _assert_allow_protocol(_run_event(_pre_tool_use(cmd), tmp_path))

class TestGarbageStdin:
    @pytest.mark.parametrize("payload", ["", "   \n\t ", "null", "[1, 2, 3]"])
    def test_non_event_stdin_never_blocks(self, payload, tmp_path):
        p = _run_payload(payload, tmp_path)
        assert p.returncode != 2, (
            "非事件 stdin 不能误阻断，实际 exit=%r" % (p.returncode,))
        assert "decision" not in p.stdout, "非事件 stdin 不能输出 block decision"
    def test_invalid_json_stdin_blocks_fail_closed(self, tmp_path):
        p = _run_payload("这不是 JSON {", tmp_path)
        assert p.returncode == 2, "无效 stdin 必须失败关闭（exit 2）"
        assert "自己坏了" in p.stderr
        d = json.loads(p.stdout.strip())
        assert d.get("decision") == "block"

pytestmark = pytest.mark.integration
