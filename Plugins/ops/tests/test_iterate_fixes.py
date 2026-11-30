#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""iterate.py 的两个真 bug 回归（2026-11-30 实测暴露）。

(a) 记录差集：`after[before:]` 位置切片会漏掉追加到**已有**账本文件里的新记录
    （轮 3 的 -85% 记录被整条丢弃）。
(b) 超时杀进程组：`subprocess.run(timeout=)` 只杀 `su`，孙进程 `claude` 变孤儿
    继续改工作区，污染下一轮的数字。
"""
import importlib.util
import json
import os
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOOP = REPO / "Plugins/ops/engine/iterate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_iterate_under_test", str(LOOP))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = _load()


def _card_with_records(tmp, recs):
    d = Path(tmp) / "Plugins/ops/skills/op-demo/runs/loop"
    d.mkdir(parents=True, exist_ok=True)
    (d / "20261130.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return Path(tmp) / "Plugins/ops/skills/op-demo"


def test_new_records_finds_append_to_existing_file(tmp_path, monkeypatch):
    card = _card_with_records(tmp_path, [{"tag": "a", "cand_ms": 1.0}])
    monkeypatch.setattr(M, "engine_records_dir", lambda c: card / "runs" / "loop")
    before = M._record_keys(card)
    with (card / "runs" / "loop" / "20261130.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"tag": "a", "cand_ms": 2.0}) + "\n")
    new = M._new_records(before, card)
    assert [r.get("cand_ms") for _, r in new] == [2.0], new


def test_new_records_empty_when_nothing_appended(tmp_path, monkeypatch):
    card = _card_with_records(tmp_path, [{"tag": "a", "cand_ms": 1.0}])
    monkeypatch.setattr(M, "engine_records_dir", lambda c: card / "runs" / "loop")
    assert M._new_records(M._record_keys(card), card) == []


def test_agent_timeout_kills_whole_process_group(tmp_path):
    pidfile = tmp_path / "child.pid"
    cmd = "bash -c 'sleep 60 & echo $! > %s; wait'" % pidfile
    t0 = time.time()
    rc, out, err, timed_out = M._run_agent(cmd, "", timeout=1, cwd=tmp_path)
    elapsed = time.time() - t0
    assert timed_out and rc is None
    assert elapsed < 15, elapsed
    # 孙进程必须已被杀（否则它会继续改工作区）
    time.sleep(0.5)
    pid = int(pidfile.read_text().strip())
    assert not os.path.exists("/proc/%d" % pid), "孙进程 %d 还活着" % pid
