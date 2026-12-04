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
    rc, out, err, timed_out = M._launch_agent(cmd, "", timeout=1, cwd=tmp_path)
    elapsed = time.time() - t0
    assert timed_out and rc is None
    assert elapsed < 15, elapsed
    # 孙进程必须已被杀（否则它会继续改工作区）
    time.sleep(0.5)
    pid = int(pidfile.read_text().strip())
    assert not os.path.exists("/proc/%d" % pid), "孙进程 %d 还活着" % pid


def test_next_pending_rotates_three_candidates(tmp_path):
    """未给 --tag 时逐轮换候选（2026-11-30 r2 空转的根因）。

    ★ 2026-12-05：原用例硬编码真实卡 op-silu-mul 的三条候选 id
    （vec4-single-pass / lds-tile / approx-exp）。那三条已在当轮被
    `direction-refuted` 合法移进 refuted 段（向量宽度已到硬件上限、
    逐元素无复用不值得走 LDS、带宽受限下计算近似无收益），于是
    `next_pending` 正确地返回空 —— 用例断言的是**已过时的卡内容**，
    不是机制。改为用夹具验证「轮换机制」本身：三条 pending 必须
    依次派到且不重复。
    """
    card = tmp_path / "card"
    (card / "bench").mkdir(parents=True)
    (card / "_common.py").write_text('VARIANTS = ("v0",)\n', encoding="utf-8")
    (card / "candidates.yaml").write_text(
        "candidates:\n"
        "- id: c1\n  variant: u1\n  status: pending\n"
        "- id: c2\n  variant: u2\n  status: pending\n"
        "- id: c3\n  variant: u3\n  status: pending\n",
        encoding="utf-8")
    cands = M.load_candidates(card)
    got, used = [], set()
    for _ in range(5):
        c = M.next_pending(cands, card, used)
        if c is None:
            break
        got.append(c["id"])
        used.add(c["id"])
    assert got == ["c1", "c2", "c3"], got


def test_next_pending_stops_when_queue_empty(tmp_path):
    card = _card_with_records(tmp_path, [])
    (card / "candidates.yaml").write_text(
        "candidates:\n- id: only\n  variant: ref-heavy\n  status: pending\n",
        encoding="utf-8")
    (card / "_common.py").write_text('VARIANTS = ("ref-heavy",)\n', encoding="utf-8")
    cands = M.load_candidates(card)
    assert M.next_pending(cands, card, set()) is None          # 变体已实现 → 不派


def test_agent_timeout_still_measures_landed_work(tmp_path, monkeypatch):
    """超时不等于没成果：agent 超时但实现已落盘时，必须继续跑引擎测量。

    实测 2026-11-30 d9b r1：agent 40 分钟超时，但 vec4.hip/.so/_common.py 都在，
    旧实现直接记 SKIPPED 并 return，照片没测。
    """
    from types import SimpleNamespace

    card = tmp_path / "card"
    (card / "bench").mkdir(parents=True)
    (card / "_common.py").write_text('VARIANTS = ("v1",)\n', encoding="utf-8")
    (card / "candidates.yaml").write_text("candidates: []\n", encoding="utf-8")
    run_root = tmp_path / "run"
    run_root.mkdir()

    monkeypatch.setattr(M, "_launch_agent", lambda *a, **k: (None, "", "", True))
    fake = {"tag": "v1", "cand_ms": 1.0, "base_ms": 2.0,
            "decision": "ACCEPTED_BITEXACT", "acc": {}, "impl": "x"}
    calls = {"n": 0}

    def _read(_card):
        # do_round 里 read_loop_records 现在被调用 3 次：① 开头的 refuted 计算、
        # ② _record_keys（测前快照）、③ _new_records（测后新增）。前两次必须
        # 返回空，否则「新增」集合会把它当成测前就有（2026-12-01 实测：只让
        # 第 1 次返回空时 cand_ms 恒为 None，测试与实现脱节）。
        calls["n"] += 1
        return [] if calls["n"] <= 2 else [(tmp_path / "l.jsonl", fake)]

    monkeypatch.setattr(M, "read_loop_records", _read)
    monkeypatch.setattr(M, "run_experiment", lambda *a, **k: (0, "", ["loop.py", "run"]))
    monkeypatch.setattr(M, "read_claim", lambda *a, **k: ("PASS", [], False, ""))
    monkeypatch.setattr(M, "floor_metrics", lambda *a, **k: (None, None))
    monkeypatch.setattr(M, "_append_record", lambda *a, **k: None)
    monkeypatch.setattr(M, "_completeness", lambda *a, **k: {"report": True})
    monkeypatch.setattr(M, "read_prev_iteration", lambda *a, **k: None)

    a = SimpleNamespace(agent_cmd="true", timeout=1, max_rounds=1)
    rec, ok = M.do_round(a, card, {"id": "c1", "variant": "v1"},
                         run_root, tmp_path / "rec", "f.jsonl", 1, None)
    assert rec["cand_ms"] == 1.0, rec
    assert rec["agent"]["timed_out"] is True
    assert rec["verdict"] in ("KEEP", "NEUTRAL"), rec
