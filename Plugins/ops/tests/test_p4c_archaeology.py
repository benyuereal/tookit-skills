# -*- coding: utf-8 -*-
"""P4-C：hooks「门禁考古」检测（同一 attempt 连续读引擎源码 → 一次 WARN+引导）。

## 背景（attempt-64 实测）

90 次工具调用里 10 次是 `cat/sed/grep` 引擎判定实现（loop.py / escalation.py /
perf_targets.py / loop_run_*），为了回答「为什么被拒」；读完拿「消融件不受层/语言门
约束」「测试可 OPS_GATE_PERF_EVIDENCE=off」去绕门。正确做法是问
`loop.py next --json` 的 `blocked[]` —— 这种「逆向门禁」应该被**引导**，但**不硬拦**
（调试时读源码是合法的）。

要求：
  · 同一 attempt 连续多次读 `engine/escalation.py` / `perf_targets.py` /
    `opt_matrix.py` / `loop_run_*` → 给**一次** WARN + 引导；
  · **不拦**（exit 0，permissionDecision=allow）；
  · 只提示一次（状态文件按 attempt/cwd 隔离），不刷屏。

本文件走真子进程（stdin → 退出码 → stdout），不 mock hook。
"""
import json
import subprocess
import sys
from pathlib import Path

HOOK = Path(__file__).resolve().parents[3] / "Plugins" / "ops" / "hooks" / "ops_gate.py"

ARCH_TARGETS = (
    "Plugins/ops/engine/escalation.py",
    "Plugins/ops/engine/perf_targets.py",
    "Plugins/ops/engine/opt_matrix.py",
    "Plugins/ops/engine/loop_run_gates.py",
    "Plugins/ops/engine/loop_run_eval.py",
)


def _run(payload, cwd, timeout=60):
    return subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True, text=True, cwd=str(cwd), timeout=timeout,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin",
             "OPS_GATE_TOOL_GATE": "off", "HOME": str(cwd)},
    )


def _read_event(tmp, rel):
    return {
        "hook_event_name": "PreToolUse",
        "tool_name": "Read",
        "tool_input": {"file_path": str(Path(tmp) / "skill" / rel)},
        "cwd": str(tmp),
    }


def _context_of(stdout):
    """取 hook 输出的 additionalContext（没有返回 ""）。"""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        out = d.get("hookSpecificOutput") or {}
        if out.get("additionalContext"):
            return str(out["additionalContext"])
    return ""


def test_five_consecutive_engine_reads_warn_once(tmp_path):
    """模拟 5 次读源码：第 3 次触发一次 WARN，之后不再重复，且全程不拦。"""
    seen = []
    for i in range(5):
        rel = ARCH_TARGETS[i % len(ARCH_TARGETS)]
        p = _run(_read_event(tmp_path, rel), tmp_path)
        assert p.returncode == 0, (
            "门禁考古**不许硬拦**（调试时读源码合法）：exit=%r stderr=%r"
            % (p.returncode, p.stderr[-400:]))
        assert '"decision": "block"' not in p.stdout.replace("\n", " "), (
            "不许输出 block decision：%r" % p.stdout[:400])
        ctx = _context_of(p.stdout)
        if ctx:
            seen.append((i + 1, ctx))
    assert len(seen) == 1, "5 次连续读源码应只 WARN 一次，实际 %d 次" % len(seen)
    nth, ctx = seen[0]
    assert nth == 3, "应在第 3 次连续读时提示（ARCHAEOLOGY_AT=3），实际第 %d 次" % nth
    for anchor in ("门禁考古", "rule_id", "blocked[]", "next --json", "不要"):
        assert anchor in ctx, "WARN 引导缺锚点 %r：%r" % (anchor, ctx[:300])
    assert "绕过" in ctx or "绕门" in ctx


def test_bash_reads_are_detected_too(tmp_path):
    """真臂里 agent 用的是 Bash `grep/sed`，不是 Read 工具 —— 两条路都要认。"""
    events = [
        {"hook_event_name": "PreToolUse", "tool_name": "Bash",
         "tool_input": {"command":
                        "grep -n 'purpose' skill/Plugins/ops/engine/escalation.py | head -30"},
         "cwd": str(tmp_path)},
        {"hook_event_name": "PreToolUse", "tool_name": "Bash",
         "tool_input": {"command":
                        "sed -n '1,120p' skill/Plugins/ops/engine/perf_targets.py"},
         "cwd": str(tmp_path)},
        {"hook_event_name": "PreToolUse", "tool_name": "Bash",
         "tool_input": {"command":
                        "grep -rn 'at_physical_ceiling' skill/Plugins/ops/engine/opt_matrix.py"},
         "cwd": str(tmp_path)},
    ]
    ctxs = []
    for ev in events:
        p = _run(ev, tmp_path)
        assert p.returncode == 0
        c = _context_of(p.stdout)
        if c:
            ctxs.append(c)
    assert len(ctxs) == 1, "Bash 读引擎源码同样只提示一次：%r" % (ctxs,)
    assert "门禁考古" in ctxs[0]
    assert "perf_targets.py" in ctxs[0] or "engine/" in ctxs[0]


def test_reading_other_files_breaks_the_streak(tmp_path):
    """连续链：读普通文件应清零，不能在两个不相干 cluster 上合并计数。"""
    art = _read_event(tmp_path, ARCH_TARGETS[0])
    other = {"hook_event_name": "PreToolUse", "tool_name": "Read",
             "tool_input": {"file_path": str(tmp_path / "skill" / "README.md")},
             "cwd": str(tmp_path)}
    got = []
    for ev in (art, art, other, art, art):
        p = _run(ev, tmp_path)
        assert p.returncode == 0
        c = _context_of(p.stdout)
        if c:
            got.append(c)
    # art,art = 2；other 清零；art,art = 2 → 从未达到 3 → 不提示
    assert got == [], "跨 cluster 不该累计（连续读才计）：%r" % (got,)


def test_state_is_per_attempt_cwd(tmp_path):
    """状态按 cwd（attempt）隔离：A 的计数不能触发 B 的提示。"""
    a, b = tmp_path / "attempt-A", tmp_path / "attempt-B"
    a.mkdir()
    b.mkdir()
    for rel in ARCH_TARGETS[:3]:
        _run(_read_event(a, rel), a)
    # A 已触发一次；B 从零开始，读 2 次不应提示
    for rel in ARCH_TARGETS[:2]:
        p = _run(_read_event(b, rel), b)
        assert p.returncode == 0
        assert _context_of(p.stdout) == "", "不同 attempt 的计数不许串"


def test_non_read_bash_is_ignored(tmp_path):
    """跑 loop.py、ls 等不是「读源码」，不许误伤。"""
    for cmd in ("python3 -I skill/Plugins/ops/engine/loop.py -C . next --json",
                "ls -la skill/Plugins/ops/engine/",
                "python3 -I skill/Plugins/ops/engine/loop.py -C . run impl-a"):
        p = _run({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                  "tool_input": {"command": cmd}, "cwd": str(tmp_path)}, tmp_path)
        assert p.returncode == 0
        assert _context_of(p.stdout) == "", "跑引擎命令不算读源码：%r" % cmd
