#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""transcript 缺陷分析器：从真臂日志自动找 workflow 缺陷。

业主 2026-12-05：「定时追踪 attempt 的 transcript，通过日志看有哪些缺陷，然后优化」。

| # | 判据 |
|---|---|
| ① | 统计工具调用/引擎调用/写文件/账本记录 |
| ② | 缺陷规则：吞 stderr、Permission denied、只读不写、只重测 champion、空转 |
| ③ | 输出 markdown（缺陷清单）+ JSON（机器可读） |
"""
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "analyze_transcript.py"


def _load():
    spec = importlib.util.spec_from_file_location("_ta_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _load()


def _write_transcript(tmp_path, events, cwd=None):
    """events: [(type, payload)] -> Claude transcript jsonl（可选指定目录）。"""
    p = (cwd or tmp_path) / "t.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for typ, payload in events:
        if typ == "use":
            msg = {"role": "assistant", "content": [
                {"type": "tool_use", "id": "x", "name": payload[0],
                 "input": payload[1]}]}
        else:
            msg = {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "x",
                 "content": payload, "is_error": False}]}
        lines.append(json.dumps({"message": msg, "timestamp": "2026-12-05T14:00:00"}))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(tmp_path)


def test_counts_and_masked_stderr(tmp_path):
    events = [
        ("use", ("Bash", {"command": "ls 2>/dev/null"})),
        ("res", "Permission denied: /workspace/tookit-skills/skill/Plugins/ops/skills/x"),
        ("use", ("Bash", {"command": "cat x 2>/dev/null"})),
        ("use", ("Bash", {"command": "grep y 2>/dev/null"})),
        ("use", ("Bash", {"command": "python3 loop.py -C . run impl-kpack"})),
    ]
    r = A.analyze(_write_transcript(tmp_path, events))
    assert r["tool_calls"] == 4, r
    assert r["engine_calls"] == 1 and r["run_calls"] == 1, r
    codes = {d["code"] for d in r["defects"]}
    assert "D-masked-stderr" in codes, r["defects"]
    assert "E-permission" in codes, r["defects"]
    assert r["masked_stderr_cmds"] == 3, r


def test_read_heavy_and_idle(tmp_path):
    events = []
    for i in range(20):
        events.append(("use", ("Read", {"file_path": "f%d" % i})))
    r = A.analyze(_write_transcript(tmp_path, events))
    codes = {d["code"] for d in r["defects"]}
    assert "B-read-heavy" in codes or "J-idle" in codes, r["defects"]
    md = A.render_md(r)
    assert "缺陷" in md and "工具调用" in md


def test_remeasure_champion_rule(tmp_path):
    """规则 L：run 指向当前 champion → 标记（换弱 base 重测不算结论）。"""
    cwd = tmp_path / "attempt"
    card = cwd / "skill/Plugins/ops/skills/op-moe-layer-l1/baselines"
    card.mkdir(parents=True)
    (card / "base.json").write_text('{"base": "impl-kpack"}', encoding="utf-8")
    ld = cwd / "skill/.artifacts/C/x/runs/loop"
    ld.mkdir(parents=True)
    (ld / "x.jsonl").write_text("", encoding="utf-8")
    events = [("use", ("Bash", {"command":
              "python3 loop.py -C . run impl-kpack --base-impl impl-a"}))]
    _write_transcript(tmp_path, events)          # transcript 在根目录
    r = A.analyze(str(tmp_path))                  # attempt 是子目录（skill/）
    codes = {d["code"] for d in r["defects"]}
    assert "L-remeasure-champion" in codes, r["defects"]


def test_benign_permission_not_flagged(tmp_path):
    """`find /` 撞到 /home、/etc 等系统目录的 Permission denied 不应报 E。"""
    events = [
        ("use", ("Bash", {"command": "find / -name x"})),
        ("res", "find: '/home/opb_a': Permission denied\nfind: '/etc/ssl/private': Permission denied"),
    ]
    r = A.analyze(_write_transcript(tmp_path, events))
    codes = {d["code"] for d in r["defects"]}
    assert "E-permission" not in codes, r["defects"]
